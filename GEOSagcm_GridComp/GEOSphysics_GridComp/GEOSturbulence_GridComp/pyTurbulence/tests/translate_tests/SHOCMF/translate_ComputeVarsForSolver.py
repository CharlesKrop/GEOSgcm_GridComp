from f90nml import Namelist
from ndsl import QuantityFactory, StencilFactory
from ndsl.stencils.testing.savepoint import DataLoader
from ndsl.constants import I_DIM, J_DIM, K_DIM, K_INTERFACE_DIM
from ndsl.stencils.testing.translate import TranslateFortranData2Py
from ndsl.utils import safe_assign_array
from ndsl.dsl.typing import Int

from pyTurbulence.SHOCMF.edmf import compute_vars_for_solver
from pyTurbulence.SHOCMF.config import SHOCMFConfiguration
from pyMoist.saturation_tables import GlobalTable_saturation_tables, get_saturation_vapor_pressure_table


class TranslateComputeVarsForSolver(TranslateFortranData2Py):
    def __init__(
        self,
        grid,
        namelist: Namelist,
        stencil_factory: StencilFactory,
    ):
        super().__init__(grid, stencil_factory)
        self.stencil_factory = stencil_factory
        self.quantity_factory = grid.quantity_factory

        # Inputs
        self.in_vars["data_vars"] = {
            "QTI": {},
            "UPA": {},
            "UPQT": {},
            "nup2": {},
            "UPW": {},
            "s_aw": {},
            "THLI": {},
            "UPTHL": {},
            "s_aw2": {},
            "s_aw3": {},
            "s_ahlqt": {},
            "s_aw3":  {},
            "s_aqt2": {},
            "s_aqt3": {},
            "exfh": {}, 
            "zw": {},
            "phis": {},
            "QLI": {},
            "QII": {},
            "UPQL": {},
            "UPQI": {},
            "UPU": {},
            "UPV": {},
            "UI": {},
            "VI": {},
            "QVI": {},
            "mftke": {},
            "UPTHV": {},
            "THV": {},
            "exf": {},
        }

        # Outputs
        self.out_vars = {
            "QTE": self.grid.compute_dict(),
            "s_aqt3": self.grid.compute_dict(),
            "s_aw": self.grid.compute_dict(),
            "s_aw2": self.grid.compute_dict(),
            "s_ahlqt": self.grid.compute_dict(),
            "s_aw3": self.grid.compute_dict(),
            "s_aqt2": self.grid.compute_dict(),
            "s_aqt3": self.grid.compute_dict(),
            "mftke": self.grid.compute_dict(),
            "s_aws": self.grid.compute_dict(),
            "s_awqv": self.grid.compute_dict(),
            "s_awql": self.grid.compute_dict(),
            "s_awqi": self.grid.compute_dict(),
            "s_awu": self.grid.compute_dict(),
            "s_awv": self.grid.compute_dict(),
            "s_buoyf": self.grid.compute_dict(),
            "s_ahl2": self.grid.compute_dict(),
            "s_ahl3": self.grid.compute_dict(),
            "s_awhl": self.grid.compute_dict(),
        }

    def extra_data_load(self, data_loader: DataLoader):
        self.constants_edmf = data_loader.load("EDMF-constants")
        self.constants_shoc = data_loader.load("SHOCMF-constants")

    def compute(self, inputs):
        config = SHOCMFConfiguration(
            **self.constants_edmf,
            **self.constants_shoc
        )

        self.quantity_factory.add_data_dimensions(
            {
                "number_of_properties": int(config.NUP),
            }
        )

        _compute_vars_for_solver = self.stencil_factory.from_dims_halo(
            func=compute_vars_for_solver,
            compute_dims=[I_DIM, J_DIM, K_DIM],
            externals={"IMPLICIT": config.IMPLICIT},
        )

        # Inputs
        UPA = QuantityFactory.zeros(
            self.quantity_factory,
            dims=[
                I_DIM,
                J_DIM,
                K_INTERFACE_DIM,
                "number_of_properties",
            ],
            units="n/a",
        )
        safe_assign_array(UPA.view[:], inputs["UPA"])

        UPQT = QuantityFactory.zeros(
            self.quantity_factory,
            dims=[
                I_DIM,
                J_DIM,
                K_INTERFACE_DIM,
                "number_of_properties",
            ],
            units="n/a",
        )
        safe_assign_array(UPQT.view[:], inputs["UPQT"])

        UPW = QuantityFactory.zeros(
            self.quantity_factory,
            dims=[
                I_DIM,
                J_DIM,
                K_INTERFACE_DIM,
                "number_of_properties",
            ],
            units="n/a",
        )
        safe_assign_array(UPW.view[:], inputs["UPW"])

        nup2 = QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM],
            units="n/a",
            dtype=Int,
        )
        safe_assign_array(nup2.view[:, :], inputs["nup2"])

        QTE = QuantityFactory.zeros(
            self.quantity_factory,
            dims=[
                I_DIM,
                J_DIM,
                K_INTERFACE_DIM,
            ],
            units="n/a",
        )

        QTI = QuantityFactory.zeros(
            self.quantity_factory,
            dims=[
                I_DIM,
                J_DIM,
                K_INTERFACE_DIM,
            ],
            units="n/a",
        )
        safe_assign_array(QTI.view[:], inputs["QTI"])

        THLI = QuantityFactory.zeros(
                    self.quantity_factory,
                    dims=[
                        I_DIM,
                        J_DIM,
                        K_INTERFACE_DIM,
                    ],
                    units="n/a",
                )
        safe_assign_array(THLI.view[:], inputs["THLI"])

        exfh = QuantityFactory.zeros(
                    self.quantity_factory,
                    dims=[  I_DIM, J_DIM,K_INTERFACE_DIM],
                    units="n/a",
                )
        safe_assign_array(exfh.view[:], inputs["exfh"])

        UPTHL = QuantityFactory.zeros(
                    self.quantity_factory,
                    dims=[
                        I_DIM,
                        J_DIM,
                        K_INTERFACE_DIM,
                        "number_of_properties",
                    ],
                    units="n/a",
                )
        safe_assign_array(UPTHL.view[:], inputs["UPTHL"])

        UPTHV = QuantityFactory.zeros(
                            self.quantity_factory,
                            dims=[
                                I_DIM,
                                J_DIM,
                                K_INTERFACE_DIM,
                                "number_of_properties",
                            ],
                            units="n/a",
                        )
        safe_assign_array(UPTHV.view[:], inputs["UPTHV"])

        zw = QuantityFactory.zeros(
                    self.quantity_factory,
                    dims=[  I_DIM, J_DIM,K_INTERFACE_DIM],
                    units="n/a",
                )
        safe_assign_array(zw.view[:], inputs["zw"])

        phis = QuantityFactory.zeros(
                    self.quantity_factory,
                    dims=[  I_DIM, J_DIM],
                    units="n/a",
                )
        safe_assign_array(phis.view[:], inputs["phis"])

        QLI = QuantityFactory.zeros(
                    self.quantity_factory,
                    dims=[  I_DIM, J_DIM,K_INTERFACE_DIM],          
            units="n/a",        
        )
        safe_assign_array(QLI.view[:], inputs["QLI"])

        QII = QuantityFactory.zeros(
                    self.quantity_factory,      
            dims=[  I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        safe_assign_array(QII.view[:], inputs["QII"])

        UPQL = QuantityFactory.zeros(
                    self.quantity_factory,
            dims=[  I_DIM, J_DIM,K_INTERFACE_DIM,"number_of_properties"],
            units="n/a",
        )
        safe_assign_array(UPQL.view[:], inputs["UPQL"])

        UPQI = QuantityFactory.zeros(
                    self.quantity_factory,
            dims=[  I_DIM, J_DIM,K_INTERFACE_DIM,"number_of_properties"],
            units="n/a",
        )
        safe_assign_array(UPQI.view[:], inputs["UPQI"])

        UPU = QuantityFactory.zeros(
                    self.quantity_factory,
            dims=[  I_DIM, J_DIM,K_INTERFACE_DIM,"number_of_properties"],
            units="n/a",
        )
        safe_assign_array(UPU.view[:], inputs["UPU"])

        UPV = QuantityFactory.zeros(
                    self.quantity_factory,      
            dims=[  I_DIM, J_DIM,K_INTERFACE_DIM,"number_of_properties"],
            units="n/a",
        )
        safe_assign_array(UPV.view[:], inputs["UPV"])

        UI = QuantityFactory.zeros(
                    self.quantity_factory,
            dims=[  I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        safe_assign_array(UI.view[:], inputs["UI"])

        VI = QuantityFactory.zeros(
                    self.quantity_factory,
            dims=[  I_DIM, J_DIM,K_INTERFACE_DIM],  
            units="n/a",
        )
        safe_assign_array(VI.view[:], inputs["VI"])

        QVI = QuantityFactory.zeros(
                    self.quantity_factory,
            dims=[  I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        safe_assign_array(QVI.view[:], inputs["QVI"])

        mftke = QuantityFactory.zeros(
                    self.quantity_factory,
            dims=[  I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        safe_assign_array(mftke.view[:], inputs["mftke"])

        THV = QuantityFactory.zeros(
                    self.quantity_factory,
            dims=[  I_DIM, J_DIM,K_DIM],
            units="n/a",
        )
        safe_assign_array(THV.view[:], inputs["THV"])   

        exf = QuantityFactory.zeros(
                    self.quantity_factory,
            dims=[  I_DIM, J_DIM,K_DIM],
            units="n/a",
        )
        safe_assign_array(exf.view[:], inputs["exf"])

        s_aqt3 = QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_aw=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_aws=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_awqv=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_awql=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_awqi=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_awu=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_awv=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
   
        s_buoyf=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_DIM],
            units="n/a",
        )
        s_aqt2=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_awqt=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_aw2=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_aw3=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_aqt3=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_ahl3=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_ahl2=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_awhl=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )
        s_ahlqt=QuantityFactory.zeros(
            self.quantity_factory,
            dims=[I_DIM, J_DIM,K_INTERFACE_DIM],
            units="n/a",
        )


        _compute_vars_for_solver(
            s_aw=s_aw,
            s_aws=s_aws,
            s_awqv= s_awqv,
            s_awql= s_awql,
            s_awqi= s_awqi,
            s_awu= s_awu,
            s_awv=  s_awv,
            s_buoyf= s_buoyf,
            s_aqt2= s_aqt2,
            s_awqt= s_awqt,
            s_aw2= s_aw2,
            s_aw3= s_aw3,
            s_aqt3= s_aqt3,
            s_ahl3= s_ahl3,
            s_ahl2= s_ahl2,
            s_awhl= s_awhl,
            s_ahlqt= s_ahlqt,
            nup2= nup2,
            UPA= UPA,
            UPQT= UPQT,
            QTI= QTI,
            QTE= QTE,
            UPW= UPW,
            exfh=exfh,
            UPTHL=UPTHL,
            THLI=THLI,
            zw=zw,
            phis=phis,
            QLI=QLI,
            QII=QII,
            UPQL=UPQL,
            UPQI=UPQI,
            UPU=UPU,
            UPV=UPV,
            UI=UI,
            VI=VI,
            QVI=QVI,
            mftke=mftke,
            UPTHV=UPTHV,
            THV=THV,
            exf=exf,
        )

        return {
            "QTE": QTE.view[:],
            "s_aqt3": s_aqt3.view[:],
            "s_aw": s_aw.view[:],
            "s_aw2": s_aw2.view[:],
            "s_ahlqt": s_ahlqt.view[:],
            "s_aw3": s_aw3.view[:],
            "s_aqt2": s_aqt2.view[:],
            "s_aqt3": s_aqt3.view[:],
            "mftke": mftke.view[:],
            "s_aws": s_aws.view[:],
            "s_awqv": s_awqv.view[:],
            "s_awql": s_awql.view[:],
            "s_awqi": s_awqi.view[:],
            "s_awu": s_awu.view[:],
            "s_awv": s_awv.view[:],
            "s_buoyf": s_buoyf.view[:],
            "s_ahl2": s_ahl2.view[:],
            "s_ahl3": s_ahl3.view[:],
            "s_awhl": s_awhl.view[:],
        }