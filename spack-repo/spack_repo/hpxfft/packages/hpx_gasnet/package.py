# SPDX-License-Identifier: (Apache-2.0 OR MIT)

from spack_repo.builtin.build_systems.generic import Package

from spack.package import *


class HpxGasnet(Package):
    """GASNet-EX built for the HPX GASNet parcelport.

    The spack package `gasnet` only installs the sources. HPX needs the library in PAR mode (the pkg-config modules
    gasnet-<conduit>-par) and a static archive that is linkable into shared objects, so the .pc files must record -fPIC
    (HPX checks that). The flags follow the build recipe of the HPX GASNet parcelport documentation.
    """

    homepage = "https://gasnet.lbl.gov"
    url = "https://gasnet.lbl.gov/EX/GASNet-2025.8.0.tar.gz"

    license("BSD-3-Clause")

    version("2025.8.0", sha256="bd5919099477d1d2f59c247d006e9d1ac017c9190c974f5e069667418e5bf48d")

    variant(
        "conduits",
        values=any_combination_of("ibv", "mpi", "udp", "smp").with_default("ibv,mpi"),
        description="Conduits to build. ibv: InfiniBand verbs; mpi: MPI conduit, also the spawner of ibv "
        "(GASNET_IBV_SPAWNER=mpi); udp: Ethernet; smp: one node",
    )

    depends_on("c", type="build")
    depends_on("cxx", type="build")
    depends_on("gmake", type="build")
    depends_on("mpi", when="conduits=mpi")
    depends_on("mpi", when="conduits=ibv")
    depends_on("rdma-core", when="conduits=ibv")

    def install(self, spec, prefix):
        pic = "-O3 -fPIC"
        options = [
            "--prefix=" + prefix,
            "--with-cflags=" + pic,
            "--with-cxxflags=" + pic,
            "--with-ldflags=-fPIC",
            "--with-mpi-cflags=" + pic,
            "--enable-par",
            "--enable-pthreads",
            "--enable-segment-large",
            "--disable-auto-conduit-detect",
            "--disable-ucx",
            "--disable-ofi",
        ]
        for conduit in ("ibv", "mpi", "udp", "smp"):
            options.append(("--enable-" if spec.satisfies("conduits=" + conduit) else "--disable-") + conduit)
        if spec.satisfies("^mpi"):
            options.append("--with-mpi-cc=" + spec["mpi"].mpicc)
        configure(*options)
        make(parallel=True)
        make("install")
