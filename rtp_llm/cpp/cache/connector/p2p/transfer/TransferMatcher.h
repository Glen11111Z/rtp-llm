#pragma once

#include "rtp_llm/cpp/cache/connector/p2p/transfer/TransferTask.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <system_error>
#include <thread>
#include <unordered_set>

namespace rtp_llm::transfer {

// Only the matcher thread touches the pending indexes. RPC and registration
// threads append events without holding a task-store lock or running user code.
template<class Context>
class TransferMatcher {
    using ContextPtr = std::shared_ptr<Context>;
    using TaskPtr = std::shared_ptr<TransferTask>;
    struct Event {
        std::string key;
        ContextPtr ctx;  // Empty for a recv registration.
    };
    struct Inbox {
        std::mutex mutex;
        std::condition_variable cv;
        std::deque<Event> events;
        std::unordered_set<std::string> subscriptions;
        bool stopping = false;

        bool push(Event event) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (stopping || (!event.ctx && subscriptions.count(event.key) == 0)) {
                    return false;
                }
                events.push_back(std::move(event));
            }
            cv.notify_one();
            return true;
        }
    };

public:
    using Dispatch = std::function<void(const ContextPtr&, const TaskPtr&)>;

    ~TransferMatcher() { stop(); }

    bool start(std::shared_ptr<TransferTaskStore> store, Dispatch dispatch) {
        store_ = std::move(store);
        dispatch_ = std::move(dispatch);
        std::weak_ptr<Inbox> weak = inbox_;
        store_->setTaskAddedCallback([weak](const std::string& key) {
            if (auto inbox = weak.lock()) {
                inbox->push({key, {}});
            }
        });
        try {
            thread_ = std::thread(&TransferMatcher::run, this);
        } catch (const std::system_error&) {
            store_->setTaskAddedCallback({});
            return false;
        }
        accepting_.store(true);
        return true;
    }

    bool started() const { return accepting_.load(); }

    void submit(const ContextPtr& ctx) {
        if (!inbox_->push({ctx->getUniqueKey(), ctx})) {
            ctx->run(false, TransferErrorCode::CANCELLED, "transfer service stopped");
        }
    }

    void stop() {
        if (accepting_.exchange(false)) {
            store_->setTaskAddedCallback({});
            {
                std::lock_guard<std::mutex> lock(inbox_->mutex);
                inbox_->stopping = true;
            }
            inbox_->cv.notify_one();
            thread_.join();
        }
    }

private:
    void run() {
        for (;;) {
            std::deque<Event> events;
            bool stopping;
            {
                std::unique_lock<std::mutex> lock(inbox_->mutex);
                auto ready = [&] { return inbox_->stopping || !inbox_->events.empty(); };
                using Clock = std::chrono::system_clock;
                const auto max_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    Clock::time_point::max().time_since_epoch()).count();
                if (deadlines_.empty() || deadlines_.begin()->first.first >= static_cast<uint64_t>(max_ms)) {
                    inbox_->cv.wait(lock, ready);
                } else {
                    const auto deadline = std::chrono::milliseconds(deadlines_.begin()->first.first);
                    inbox_->cv.wait_until(lock, Clock::time_point(deadline), ready);
                }
                events.swap(inbox_->events);
                stopping = inbox_->stopping;
            }
            if (stopping) {
                for (auto& event : events) {
                    if (event.ctx) {
                        event.ctx->run(false, TransferErrorCode::CANCELLED, "transfer service stopped");
                    }
                }
                for (auto& entry : deadlines_) {
                    entry.second->run(false, TransferErrorCode::CANCELLED, "transfer service stopped");
                }
                deadlines_.clear();
                waiting_.clear();
                return;
            }

            const auto now = static_cast<uint64_t>(currentTimeMs());
            while (!deadlines_.empty() && deadlines_.begin()->first.first <= now) {
                auto first = deadlines_.begin();
                auto bucket = waiting_.find(first->second->getUniqueKey());
                bucket->second.erase(first->first.second);
                if (bucket->second.empty()) {
                    unsubscribe(bucket->first);
                    waiting_.erase(bucket);
                }
                auto ctx = std::move(first->second);
                deadlines_.erase(first);
                dispatch_(ctx, {});
            }
            for (auto& event : events) {
                if (event.ctx) {
                    onArrival(event);
                } else {
                    onRegistration(event.key);
                }
            }
        }
    }

    void onArrival(Event& event) {
        if (event.ctx->isTimeout()) {
            dispatch_(event.ctx, {});
            return;
        }
        if (waiting_.find(event.key) == waiting_.end()) {
            if (auto task = store_->getTask(event.key)) {
                dispatch_(event.ctx, task);
                return;
            }
            {
                std::lock_guard<std::mutex> lock(inbox_->mutex);
                inbox_->subscriptions.insert(event.key);
            }
            // Registration between the first lookup and subscription may have
            // skipped its notification. Recheck once, outside the inbox lock.
            if (auto task = store_->getTask(event.key)) {
                unsubscribe(event.key);
                dispatch_(event.ctx, task);
                return;
            }
        }
        const auto deadline = event.ctx->getDeadlineMs();
        const auto seq = sequence_++;
        waiting_[event.key].emplace(seq, deadline);
        deadlines_.emplace(std::make_pair(deadline, seq), std::move(event.ctx));
    }

    void onRegistration(const std::string& key) {
        auto bucket = waiting_.find(key);
        if (bucket == waiting_.end()) {
            return;
        }
        auto task = store_->getTask(key);
        if (!task) {
            return;
        }
        unsubscribe(key);
        for (auto [seq, deadline] : bucket->second) {
            auto entry = deadlines_.find({deadline, seq});
            auto ctx = std::move(entry->second);
            deadlines_.erase(entry);
            dispatch_(ctx, task);
        }
        waiting_.erase(bucket);
    }

    void unsubscribe(const std::string& key) {
        std::lock_guard<std::mutex> lock(inbox_->mutex);
        inbox_->subscriptions.erase(key);
    }

    std::shared_ptr<Inbox> inbox_ = std::make_shared<Inbox>();
    std::shared_ptr<TransferTaskStore> store_;
    Dispatch dispatch_;
    std::atomic<bool> accepting_{false};
    std::thread thread_;
    uint64_t sequence_ = 0;
    // Sequence distinguishes equal deadlines and preserves arrival order for one key.
    std::map<std::pair<uint64_t, uint64_t>, ContextPtr> deadlines_;
    std::map<std::string, std::map<uint64_t, uint64_t>> waiting_;
};

}  // namespace rtp_llm::transfer
