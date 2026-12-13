#include "l0_common.h"
#include "models/qwen4/kernels/tree_walk.cuh"

#include <cuda/atomic>

#include <chrono>
#include <fstream>
#include <memory>

namespace {

using namespace seppia::models::qwen4::kernels_q4;
using namespace seppia::test::l0;
using Clock = std::chrono::steady_clock;
using Signal = ::cuda::atomic_ref<int, ::cuda::thread_scope_system>;

struct Input {
    int pos;
    int32_t tokens[8];
    uint32_t paths[8];
    int32_t targets[8];
};

enum class Reason { running, cap, fallback, capacity, pressure, cancel, stop, length };

struct Channel {
    int cursor;
    int end;
    int position;
    int available;
    int free_rows;
    int remaining;
    int stop;
    int cancel;
    int published;
    int gap;
    Reason reason;
    TreeResult output[4];
};

__global__ void step_kernel(const Input* inputs, Channel* ch, int cap,
                            cudaGraphConditionalHandle handle, bool conditional) {
    const int lane = static_cast<int>(threadIdx.x);
    constexpr unsigned mask = 0xffu;
    const int count = __shfl_sync(mask, lane ? 0 : ch->published, 0);
    int status = 0;
    if (!lane) {
        Reason reason = ch->reason;
        if (reason == Reason::running) {
            if (Signal(ch->cancel).load(::cuda::memory_order_acquire)) reason = Reason::cancel;
            else if (ch->cursor >= ch->end || inputs[ch->cursor].pos != ch->position)
                reason = Reason::fallback;
            else if (ch->remaining < 8) reason = Reason::length;
            else if (ch->free_rows < 8) reason = Reason::capacity;
            else if (ch->available < 8) reason = Reason::pressure;
        }
        ch->reason = reason;
        status = static_cast<int>(reason);
    }
    if (__shfl_sync(mask, status, 0) != 0) {
        if (!lane && conditional) cudaGraphSetConditional(handle, 0);
        return;
    }
    const auto& item = inputs[ch->cursor];
    auto& result = ch->output[count];
    walk_tree(item.tokens, item.paths, item.targets, ch->position, ch->remaining, ch->free_rows,
              lane == 0 && ch->stop >= 0, ch->stop, result);
    if (lane) return;
    ++ch->cursor;
    ch->position = result.next_pos;
    ch->free_rows -= result.emitted;
    ch->remaining -= result.emitted;
    ch->available -= result.emitted;
    if (result.stop) ch->reason = Reason::stop;
    else if (ch->remaining == 0) ch->reason = Reason::length;
    else if (count + 1 == cap) ch->reason = Reason::cap;
    Signal(ch->published).store(count + 1, ::cuda::memory_order_release);
    if (ch->gap && count == 0) {
        const auto begin = clock64();
        while (clock64() - begin < 5000000ULL) {
            if (Signal(ch->cancel).load(::cuda::memory_order_acquire)) break;
            __nanosleep(256);
        }
    }
    if (conditional) cudaGraphSetConditional(handle, ch->reason == Reason::running);
}

struct Batch {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    Batch() = default;
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;
    ~Batch() {
        if (exec) (void)cudaGraphExecDestroy(exec);
        if (graph) (void)cudaGraphDestroy(graph);
    }

    void create(const Input* inputs, Channel* ch, int cap, bool conditional) {
        CUDA_CHECK(cudaGraphCreate(&graph, 0));
        auto body = graph;
        cudaGraphConditionalHandle h{};
        if (conditional) {
            CUDA_CHECK(cudaGraphConditionalHandleCreate(&h, graph, 1, cudaGraphCondAssignDefault));
            cudaGraphNodeParams n{};
            n.type = cudaGraphNodeTypeConditional;
            n.conditional.handle = h;
            n.conditional.type = cudaGraphCondTypeWhile;
            n.conditional.size = 1;
            cudaGraphNode_t node{};
#if CUDART_VERSION >= 13000
            CUDA_CHECK(cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &n));
#else
            CUDA_CHECK(cudaGraphAddNode(&node, graph, nullptr, 0, &n));
#endif
            body = n.conditional.phGraph_out[0];
        }
        void* args[] = {&inputs, &ch, &cap, &h, &conditional};
        cudaKernelNodeParams k{};
        k.func = reinterpret_cast<void*>(step_kernel);
        k.blockDim = dim3(8);
        k.gridDim = dim3(1);
        k.kernelParams = args;
        cudaGraphNode_t prev{};
        for (int i = 0; i < (conditional ? 1 : cap); ++i) {
            cudaGraphNode_t next{};
            CUDA_CHECK(cudaGraphAddKernelNode(&next, body, i ? &prev : nullptr, i ? 1 : 0, &k));
            prev = next;
        }
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    }
};

TreeResult oracle(const Input& in, int stop = -1) {
    TreeResult out{};
    for (;;) {
        const int row = out.winner;
        const int token = in.targets[row];
        out.tokens[out.emitted++] = token;
        out.anchor = token;
        out.stop = token == stop;
        if (out.stop) break;
        int child = 0;
        for (int j = row + 1; j < 8; ++j) {
            if (static_cast<int>((in.paths[j] >> 27) & 7) == row && in.tokens[j] == token) {
                child = j;
                break;
            }
        }
        if (!child) break;
        out.winner = child;
    }
    out.path = in.paths[out.winner] | (in.paths[0] & 0x80000000u);
    out.carry = out.winner != 7;
    out.next_pos = in.pos + out.emitted;
    return out;
}

std::vector<Input> read_inputs(const char* path) {
    std::vector<Input> result;
    if (path) {
        std::ifstream file(path);
        Input item{};
        while (file >> item.pos) {
            for (auto& token : item.tokens) file >> token;
            for (auto& p : item.paths) file >> p;
            for (auto& target : item.targets) file >> target;
            SEPPIA_TEST_CHECK(file && item.pos >= 0 && item.pos < 1000000);
            result.push_back(item);
        }
        SEPPIA_TEST_CHECK(file.eof() && result.size() >= 4 && result.size() <= 16384);
    } else {
        int pos = 101;
        for (int i = 0; i < 256; ++i) {
            Input item{};
            item.pos = pos;
            for (int j = 0; j < 8; ++j) {
                item.tokens[j] = pos + j;
                item.targets[j] = j < i % 8 ? pos + j + 1 : 5000;
                if (j) item.paths[j] = static_cast<unsigned>(j - 1) << 27;
            }
            pos += i % 8 + 1;
            result.push_back(item);
        }
    }
    return result;
}

double us(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::micro>(b - a).count();
}

double quantile(std::vector<double> samples, double q) {
    std::sort(samples.begin(), samples.end());
    return samples[static_cast<std::size_t>((samples.size() - 1) * q)];
}

void check(const TreeResult& out, const TreeResult& want) {
    SEPPIA_TEST_CHECK(out.emitted == want.emitted && out.anchor == want.anchor &&
                      out.next_pos == want.next_pos && out.winner == want.winner &&
                      out.path == want.path && out.stop == want.stop && out.carry == want.carry);
    SEPPIA_TEST_CHECK(std::equal(want.tokens, want.tokens + want.emitted, out.tokens));
}

void run(GpuContext& ctx, const std::vector<Input>& items, const Input* device,
         int cap, bool conditional) {
    auto memory = seppia::cuda::try_map(sizeof(Channel));
    SEPPIA_TEST_CHECK(memory.has_value());
    auto* ch = std::construct_at(static_cast<Channel*>(memory->data()));
    Batch batch;
    batch.create(device, static_cast<Channel*>(memory->device_ptr()), cap, conditional);
    const auto stream = ctx.stream.get();
    auto reset = [&](int index) {
        *ch = {};
        ch->cursor = index;
        ch->position = items[index].pos;
        ch->end = static_cast<int>(items.size());
        ch->stop = -1;
        ch->remaining = ch->free_rows = ch->available = 32;
    };
    auto launch = [&]() { CUDA_CHECK(cudaGraphLaunch(batch.exec, stream)); };
    auto wait = [&]() { launch(); ctx.sync(); };
    for (int i = 0; i < 20; ++i) {
        reset(0);
        wait();
    }
    std::vector<double> latency;
    std::vector<double> first;
    std::vector<double> gaps;
    int groups = 0;
    int early = 0;
    int emitted = 0;
    const int n = static_cast<int>(items.size());
    for (int i = 0; i < n;) {
        reset(i);
        const auto begin = Clock::now();
        launch();
        const auto err = cudaStreamQuery(stream);
        if (err != cudaErrorNotReady) CUDA_CHECK(err);
        int seen = 0;
        auto last = begin;
        do {
            const int ready = Signal(ch->published).load(::cuda::memory_order_acquire);
            if (ready > seen) {
                const auto now = Clock::now();
                if (!seen) first.push_back(us(begin, now));
                else gaps.push_back(us(last, now));
                if (ready < cap) ++early;
                for (; seen < ready; ++seen) {
                    check(ch->output[seen], oracle(items[i + seen]));
                    emitted += ch->output[seen].emitted;
                }
                last = now;
            }
            if (seen == cap || Clock::now() - begin > std::chrono::milliseconds(20)) break;
            const auto e = cudaStreamQuery(stream);
            if (e == cudaSuccess) break;
            if (e != cudaErrorNotReady) CUDA_CHECK(e);
        } while (true);
        ctx.sync();
        const auto elapsed = us(begin, Clock::now());
        SEPPIA_TEST_CHECK(ch->published > 0 && ch->published <= cap && ch->cursor == i + ch->published);
        latency.push_back(elapsed / ch->published);
        if (!seen) first.push_back(us(begin, Clock::now()));
        for (; seen < ch->published; ++seen) {
            check(ch->output[seen], oracle(items[i + seen]));
            emitted += ch->output[seen].emitted;
        }
        SEPPIA_TEST_CHECK(ch->position == oracle(items[ch->cursor - 1]).next_pos);
        if (ch->cursor < n && ch->published != cap) {
            SEPPIA_TEST_CHECK(ch->reason == Reason::fallback && items[ch->cursor].pos != ch->position);
        }
        i = ch->cursor;
        ++groups;
    }

    reset(0);
    ch->available = 7;
    wait();
    SEPPIA_TEST_CHECK(!ch->published && ch->reason == Reason::pressure);
    reset(0);
    ch->free_rows = 7;
    wait();
    SEPPIA_TEST_CHECK(!ch->published && ch->reason == Reason::capacity);
    reset(0);
    ch->remaining = 7;
    wait();
    SEPPIA_TEST_CHECK(!ch->published && ch->reason == Reason::length);
    reset(0);
    ch->position++;
    wait();
    SEPPIA_TEST_CHECK(!ch->published && ch->reason == Reason::fallback);
    reset(0);
    ch->cancel = 1;
    wait();
    SEPPIA_TEST_CHECK(!ch->published && ch->reason == Reason::cancel);
    reset(0);
    ch->stop = items[0].targets[0];
    wait();
    SEPPIA_TEST_CHECK(ch->published == 1 && ch->reason == Reason::stop);
    check(ch->output[0], oracle(items[0], ch->stop));

    std::vector<double> cancel;
    if (cap > 1) {
        for (int i = 0; i < 60 && cancel.size() < 40; ++i) {
            reset(0);
            ch->gap = 1;
            launch();
            const auto timeout = Clock::now() + std::chrono::milliseconds(50);
            while (!Signal(ch->published).load(::cuda::memory_order_acquire)) {
                const auto e = cudaStreamQuery(stream);
                if (e != cudaErrorNotReady) CUDA_CHECK(e);
                SEPPIA_TEST_CHECK(Clock::now() < timeout);
            }
            const auto begin = Clock::now();
            Signal(ch->cancel).store(1, ::cuda::memory_order_release);
            ctx.sync();
            const auto elapsed = us(begin, Clock::now());
            if (ch->published > 1) continue;
            SEPPIA_TEST_CHECK(ch->published == 1 && ch->reason == Reason::cancel);
            cancel.push_back(elapsed);
            const int resume_pos = ch->position;
            const int resume_index = ch->cursor;
            check(ch->output[0], oracle(items[0]));
            reset(resume_index);
            if (ch->position == resume_pos) {
                ch->position = resume_pos;
                wait();
                check(ch->output[0], oracle(items[resume_index]));
            }
        }
        SEPPIA_TEST_CHECK(cancel.size() == 40);
    }
    std::printf("[bounded] mode=%s cap=%d inputs=%d groups=%d emitted=%d partial_reads=%d "
                "us_per_step=%.3f first_p95=%.3f gaps=%zu gap_p95=%.3f cancels=%zu cancel_p95=%.3f\n",
                conditional ? "while" : "fixed", cap, n, groups, emitted, early,
                quantile(latency, 0.5), quantile(first, 0.95), gaps.size(),
                gaps.empty() ? 0.0 : quantile(gaps, 0.95), cancel.size(),
                cancel.empty() ? 0.0 : quantile(cancel, 0.95));
}

}  // namespace

int main(int argc, char** argv) {
    if (skip_without_gpu()) return 77;
    return seppia::test::run("qwen4_rounds", [&] {
        GpuContext ctx;
        const auto inputs = read_inputs(argc == 2 ? argv[1] : nullptr);
        DeviceArray<Input> device(inputs);
        for (bool conditional : {false, true}) {
            if (conditional && !ctx.facts.has_graph_conditionals) continue;
            for (int cap : {1, 2, 4}) run(ctx, inputs, device.get(), cap, conditional);
        }
    });
}
