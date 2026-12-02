#include "cyfold/CyFold.h"
#include <CyInsightLib/CyInsight.hpp>
#include <CyInsightLib/Trace.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#if defined(CYFOLD_TRACE_TEST_GPU)
#include "cyfold/gpu/VulkanRunner.h"
#endif

namespace {
struct Capture : cyi::TraceVisitor {
    std::map<uint64_t, std::string> sites;
    std::set<std::string> scopes;
    std::set<uint32_t> jobThreads;
    std::map<std::string, uint64_t> metrics;
    bool loggedError = false;
    bool sawGpu = false;

    void Site(const cyi::SiteInfo& site) override { sites[site.id] = site.name; }
    void Event(const cyi::TraceEvent& event) override {
        const auto& name = sites[event.site];
        if (event.kind == cyi::Kind::Scope) {
            scopes.insert(name);
            if (name == "CyFold.Job") jobThreads.insert(event.thread);
        } else if (event.kind == cyi::Kind::Value && event.value.type == cyi::NumericType::UInt64) {
            metrics[name] = event.value.AsUnsigned();
        } else if (event.kind == cyi::Kind::Log && event.level == cyi::Level::Error) {
            loggedError = true;
        } else if (event.kind == cyi::Kind::GpuZone && name == "CyFold.Vulkan.Compute") {
            sawGpu = event.end_ns > event.timestamp_ns && (event.flags & cyi::UnalignedGpu) != 0;
        }
    }
};
} // namespace

int main() {
    cyi::Session session;
    cyi::Config config;
    config.file = "cyfold-trace-regression.cytrace";
    config.max_threads = 16;
    config.events_per_thread = 16384;
    std::string error;
    if (!session.Start(config, error)) {
        std::cerr << error << '\n';
        return 1;
    }
    CYI_THREAD_NAME("Host application");
    std::vector<uint8_t> input(4u * 65536u);
    for (size_t i = 0; i < input.size(); ++i) input[i] = static_cast<uint8_t>((i / 19u + i % 23u) & 255u);
    std::vector<uint8_t> encoded;
    bool correct = true;
    {
        CYI_SCOPE("Host.Application");
        cyfold::DefaultJobSystem jobs(3);
        // Exercise the application's externally owned pool before encoding.
        jobs.parallelFor(3, [&](uint32_t) { CYI_SCOPE("Host.Job"); });
        for (auto layout : {cyfold::FrameLayout::Classic, cyfold::FrameLayout::Parallel}) {
            for (auto profile : {cyfold::Profile::Fast, cyfold::Profile::Balanced,
                                 cyfold::Profile::Structured, cyfold::Profile::Texture}) {
                cyfold::CompressOptions options;
                options.frameLayout = layout;
                options.profile = profile;
                options.level = 3;
                options.maxThreads = 3;
                options.jobSystem = &jobs;
                auto result = cyfold::compress(input, options);
                if (!result) { correct = false; continue; }
                encoded = std::move(result.value());
                std::vector<uint8_t> output(input.size());
                auto decoded = cyfold::decompressToBuffer(encoded, output, {}, jobs);
                correct = correct && decoded.isOk() && output == input;
            }
        }
        const std::vector<uint8_t> invalid{1, 2, 3};
        correct = correct && !cyfold::inspectFrame(invalid).isOk();
#if defined(CYFOLD_TRACE_TEST_GPU)
        cyfold::gpu::VulkanRunner runner;
        cyfold::gpu::VulkanRunnerConfig gpu;
        gpu.shaderSpvDir = CYFOLD_SHADER_BINARY_DIR;
        if (!runner.initialize(gpu).isOk()) {
            correct = false;
        } else {
            std::vector<uint8_t> output;
            // Also captures device durations when the caller does not ask for stats.
            correct = runner.decompressFrame(encoded, output).isOk() && output == input && correct;
        }
#endif
    }
    session.Stop(); // all CyFold workers and runners have been destroyed
    const auto snapshot = session.Read();
    Capture capture;
    cyi::TraceSummary summary;
    if (!cyi::ReadTrace(config.file, capture, summary, error, false)) {
        std::cerr << error << '\n';
        return 1;
    }
    for (const char* name : {"Host.Application", "CyFold.Compress", "CyFold.DecodeFrame",
                             "CyFold.ParallelFor", "CyFold.Job", "CyFold.Fast.Encode",
                             "CyFold.Balanced.Encode", "CyFold.Structured.Encode", "CyFold.Texture.Encode"}) {
        if (capture.scopes.count(name) == 0) {
            std::cerr << "Missing scope: " << name << '\n';
            correct = false;
        }
    }
    correct = correct && capture.loggedError && summary.complete && summary.dropped == 0 &&
              summary.oversized == 0 && snapshot.error.empty() &&
              capture.metrics["CyFold.Compress.InputBytes"] == input.size() &&
              capture.metrics["CyFold.Decompress.OutputBytes"] == input.size();
#if defined(CYFOLD_TRACE_TEST_GPU)
    correct = correct && capture.sawGpu;
#endif
    if (!correct) {
        std::cerr << "Trace regression failed; dropped=" << summary.dropped << '\n';
        return 1;
    }
    std::cout << "Host session captured CyFold scopes, metrics and errors across CPU workers"
#if defined(CYFOLD_TRACE_TEST_GPU)
              << " and device timestamps"
#endif
              << ".\n";
    return 0;
}
