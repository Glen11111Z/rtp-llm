#include "rtp_llm/cpp/cache/connector/p2p/transfer/tcp/TcpTransferService.h"

#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferErrorCode.h"
#include "rtp_llm/cpp/utils/Logger.h"

namespace rtp_llm {
namespace transfer {
namespace tcp {

TcpTransferService::TcpTransferService(const std::shared_ptr<TransferTaskStore>& task_store,
                                       const kmonitor::MetricsReporterPtr&       metrics_reporter):
    task_store_(task_store), metrics_reporter_(metrics_reporter), cuda_copy_util_(std::make_unique<CudaCopyUtil>()) {}

TcpTransferService::~TcpTransferService() {
    matcher_.stop();
    if (worker_thread_pool_) {
        worker_thread_pool_->stop();
    }
}

bool TcpTransferService::init(int64_t /*wait_check_interval_us*/, int worker_thread_count) {
    worker_thread_pool_ = std::make_shared<autil::LockFreeThreadPool>(
        worker_thread_count, 20, nullptr, "TcpTransferServiceWorker", false);
    if (!worker_thread_pool_->start()) {
        RTP_LLM_LOG_ERROR("start worker thread pool failed");
        return false;
    }
    return matcher_.start(task_store_, [this](const auto& ctx, const auto& task) { dispatchMatched(ctx, task); });
}

void TcpTransferService::transfer(::google::protobuf::RpcController*                  controller,
                                  const ::tcp_transfer::TcpLayerBlockTransferRequest* request,
                                  ::tcp_transfer::TcpLayerBlockTransferResponse*      response,
                                  ::google::protobuf::Closure*                        done) {
    if (!matcher_.started() || !worker_thread_pool_) {
        RTP_LLM_LOG_WARNING("TcpTransferService transfer failed: service not initialized");
        response->set_error_code(::tcp_transfer::TCP_TRANSFER_NOT_INITIALIZED);
        response->set_error_message("TcpTransferService not initialized");
        done->Run();
        return;
    }
    auto ctx = std::make_shared<TcpTaskContext>(controller, request, response, done, metrics_reporter_);
    if (ctx->isTimeout()) {
        ctx->run(false, TransferErrorCode::TIMEOUT, "TCP transfer expired before matching");
        return;
    }
    matcher_.submit(ctx);
}

void TcpTransferService::dispatchMatched(const std::shared_ptr<TcpTaskContext>& ctx,
                                         const std::shared_ptr<TransferTask>& task) {
    if (!task || ctx->isTimeout()) {
        ctx->run(false, TransferErrorCode::TIMEOUT, "TCP transfer expired before matching");
        return;
    }
    ctx->setTask(task);
    if (task->done()) {
        const auto ec = task->errorCode();
        ctx->run(ec == TransferErrorCode::OK, ec, task->errorMessage());
        return;
    }
    if (ctx->isTimeout()) {
        ctx->run(false, TransferErrorCode::TIMEOUT, "matched TCP transfer expired before worker enqueue");
        return;
    }
    if (ctx->isCancelled()) {
        ctx->run(false, TransferErrorCode::CANCELLED, "matched TCP transfer cancelled before worker enqueue");
        return;
    }
    auto ret = worker_thread_pool_->pushTask([this, ctx]() { this->transferViaTcp(ctx); });
    if (ret != autil::ThreadPoolBase::ERROR_NONE) {
        ctx->run(false, TransferErrorCode::QUEUE_REJECTED, "push TCP task to thread pool failed");
    }
}

void TcpTransferService::transferViaTcp(const std::shared_ptr<TcpTaskContext>& ctx) {
    if (ctx->isTimeout()) {
        ctx->run(false, TransferErrorCode::TIMEOUT, "TCP transfer expired in the Decode worker queue");
        return;
    }
    if (!ctx->startTransfer()) {
        ctx->run(false, TransferErrorCode::CANCELLED, "recv task cancelled before transfer started");
        return;
    }
    if (!ctx->executeCopy(*cuda_copy_util_)) {
        ctx->run(false, ctx->copyErrorCode(), ctx->copyErrorMessage());
        return;
    }
    ctx->run(true);
}

}  // namespace tcp
}  // namespace transfer
}  // namespace rtp_llm
