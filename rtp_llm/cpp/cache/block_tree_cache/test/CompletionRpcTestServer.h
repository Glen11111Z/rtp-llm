#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <memory>
#include <string>
#include <utility>

#include <grpcpp/grpcpp.h>

#include "rtp_llm/cpp/model_rpc/proto/model_rpc_service.grpc.pb.h"

namespace rtp_llm::block_tree_cache_test {

class WorkerRecoveryObserver {
public:
    static constexpr std::chrono::milliseconds force_timeout = std::chrono::hours(24);

    explicit WorkerRecoveryObserver(TransferCompletionStatePB expected): expected_(expected) {}

    bool missing() const { return expected_ == TRANSFER_COMPLETION_UNKNOWN; }

    bool queriesAllowed() {
        std::lock_guard<std::mutex> lock(mutex_);
        return queries_allowed_;
    }

    void allowQueries() {
        std::lock_guard<std::mutex> lock(mutex_);
        queries_allowed_ = true;
    }

    void observe(const FunctionResponsePB& response, bool forced) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (response.has_completion_query() && response.completion_query().entries_size() == 1) {
            const auto& entry = response.completion_query().entries(0);
            if (entry.state() == expected_ && entry.admission_closed() == missing())
                queried_trace_ = entry.key().trace_id();
        } else if (response.has_completion_forget() && response.completion_forget().entries_size() == 1) {
            const auto& entry = response.completion_forget().entries(0);
            if (entry.status() != TRANSFER_FORGET_DONE || forced != !missing())
                return;
            forgotten_trace_ = entry.key().trace_id();
        }
        cv_.notify_all();
    }

    bool waitForQuery(const std::string& trace) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(10), [&] { return queried_trace_ == trace; });
    }

    bool waitForForget(const std::string& trace) {
        std::unique_lock<std::mutex> lock(mutex_);
        return cv_.wait_for(lock, std::chrono::seconds(10), [&] { return forgotten_trace_ == trace; });
    }

private:
    TransferCompletionStatePB expected_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::string queried_trace_;
    std::string forgotten_trace_;
    bool queries_allowed_{false};
};

class CompletionRpcTestServer final: public RpcService::Service {
public:
    using Handler = std::function<grpc::Status(size_t, const FunctionRequestPB&, FunctionResponsePB&)>;

    CompletionRpcTestServer(size_t rank, Handler handler): rank_(rank), handler_(std::move(handler)) {}

    ~CompletionRpcTestServer() {
        if (server_) {
            server_->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(2));
            server_->Wait();
        }
    }

    bool start() {
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port_);
        builder.RegisterService(this);
        server_ = builder.BuildAndStart();
        return server_ && port_ > 0;
    }

    std::string address() const { return "127.0.0.1:" + std::to_string(port_); }

    grpc::Status ExecuteFunction(grpc::ServerContext*, const FunctionRequestPB* request,
                                 FunctionResponsePB* response) override {
        return handler_(rank_, *request, *response);
    }

private:
    size_t rank_;
    Handler handler_;
    int port_{0};
    std::unique_ptr<grpc::Server> server_;
};

}
