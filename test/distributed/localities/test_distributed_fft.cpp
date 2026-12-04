// Distributed FFT correctness test: one case per process invocation (see run_localities.sh).
// Every locality builds its block of a deterministic random input, runs the FFT and compares its output block with a
// naive DFT reference. With --expect_throw the case passes only if initialize rejects the input on every locality.
#include "common.hpp"

using namespace dist_test;

namespace
{
int hpx_main(hpx::program_options::variables_map &vm)
{
    params p;
    p.mode = vm["mode"].as<std::string>();
    p.run = vm["run"].as<std::string>();
    p.nx = vm["nx"].as<std::size_t>();
    p.ny = vm["ny"].as<std::size_t>();
    p.nz = vm["nz"].as<std::size_t>();
    p.transposed = vm["transposed"].as<bool>();
    p.expect_throw = vm["expect_throw"].as<bool>();
    p.uneven_x = vm["uneven_x"].as<bool>();
    p.call_twice = vm["call_twice"].as<bool>();
    p.late_setter = vm["late_setter"].as<bool>();
    p.size_arg = vm["size_arg"].as<long>();
    p.expect_msg = vm["expect_msg"].as<std::string>();
    try
    {
        if (p.mode == "2d")
        {
            run_2d(p);
        }
        else if (p.mode == "shared")
        {
            run_shared(p);
        }
        else if (p.mode == "helpers")
        {
            run_helpers(p);
        }
        else if (p.mode == "agas2d")
        {
            run_agas_2d(p);
        }
        else if (p.mode == "shared2d")
        {
            run_shared_2d(p);
        }
        else if (p.mode == "wisdom")
        {
            run_wisdom(p);
        }
        else if (p.mode == "reuse")
        {
            run_reuse(p);
        }
        else if (p.mode == "shape")
        {
            run_shape(p);
        }
        else if (p.mode == "measurements")
        {
            run_measurements(p);
        }
        else if (p.mode == "getters")
        {
            run_getters(p);
        }
        else if (p.mode == "slab" || p.mode == "pencil")
        {
            run_3d(p, p.mode == "pencil");
        }
        else
        {
            throw std::invalid_argument("unknown mode " + p.mode);
        }
    }
    catch (const std::exception &e)
    {
        report(p, hpx::get_locality_id(), false, std::string("exception: ") + e.what());
    }
    return hpx::finalize();
}
}  // namespace

int main(int argc, char *argv[])
{
    using namespace hpx::program_options;
    options_description d;
    d.add_options()("mode", value<std::string>()->default_value("slab"), "slab, pencil or 2d")(
        "run", value<std::string>()->default_value("scatter"), "communication run flag")(
        "nx", value<std::size_t>()->default_value(8))("ny", value<std::size_t>()->default_value(8))(
        "nz", value<std::size_t>()->default_value(6))("transposed", value<bool>()->default_value(false))(
        "expect_throw", value<bool>()->default_value(false))("call_twice", value<bool>()->default_value(false))(
        "late_setter", value<bool>()->default_value(false))("uneven_x", value<bool>()->default_value(false))(
        "size_arg", value<long>()->default_value(-1))("expect_msg", value<std::string>()->default_value(""));
    hpx::init_params ip;
    ip.desc_cmdline = d;
    ip.cfg = { "hpx.run_hpx_main!=1" };
    int rc = hpx::init(hpx_main, argc, argv, ip);
    return rc != 0 ? rc : g_failed;
}
