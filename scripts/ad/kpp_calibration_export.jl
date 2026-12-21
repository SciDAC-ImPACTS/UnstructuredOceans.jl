# re-export the LBFGS iterations of kpp_calib_<tag>.jls with full precision
using Serialization, Printf
const RI0 = 0.25; const KB0 = 1.0e-5
for tag in ARGS
    rs = deserialize(joinpath(get(ENV, "KPP_OUT", pwd()), "kpp_calib_$(tag).jls"))
    open(joinpath(get(ENV, "KPP_OUT", pwd()), "kpp_calib_iters_$(tag).csv"), "w") do io
        println(io, "start,iter,Ri,Kb,J,gnorm,errRi,errKb")
        for r in rs, it in r.iters
            @printf(io, "%s,%d,%.17e,%.17e,%.17e,%.6e,%.6e,%.6e\n", r.name, it.iter, RI0 * exp(it.x[1]),
                    KB0 * exp(it.x[2]), it.J, it.gnorm, expm1(it.x[1]), expm1(it.x[2]))
        end
    end
end
