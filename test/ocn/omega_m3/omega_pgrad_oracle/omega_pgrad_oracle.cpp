// Standalone oracle for the Julia OmegaPGrad port (UO_m3 src/ocn/OmegaPGrad.jl).
//
// Omega's own PGrad code is compiled here unmodified: PGradRecon.h and
// PGradFiniteVolume.h are #included as-is, and the PressureGradCentered /
// PressureGradFiniteVolume functors, PressureGrad::computeReconSlopes,
// PressureGrad::computeColumnScan and the functor constructors are pasted in
// verbatim by build.sh (gen/*.inc). Only the surroundings are mocked: Kokkos
// views and team loops (stubs/OmegaKokkos.h, serial), and minimal HorzMesh /
// VertCoord / Eos / PressureGrad shells holding the members that code reads.
// PressureGrad::computePressureGrad is transcribed below (dispatch only).
//
// C API: arrays are row-major (ICell, K) / (IEdge, K), layer indices 0-based
// as in Omega.
#include <cmath>

#include "PGradFiniteVolume.h"
#include "PGradRecon.h"

namespace OMEGA {

constexpr Real Gravity = 9.80665_Real; // GlobalConstants.h

#include "chunks.inc"

struct HorzMesh {
   Array2DI4 CellsOnEdge;
   Array1DReal DcEdge;
};
struct VertCoord {
   Array2DReal EdgeMask;
   Array1DI4 MinLayerEdgeBot, MaxLayerEdgeTop;
};
struct Eos {
   Array2DReal SpecVol, SpecVolDCt, SpecVolDSa, SpecVolDP;
};

enum class PressureGradVertRecon { Linear };

#include "functors.inc"
#include "ctors.inc"

// Shell of class PressureGrad (PGrad.h) with the members the column scan reads.
class PressureGrad {
 public:
   I4 NEdgesAll = 0, NCellsAll = 0, NVertLayers = 0;
   Array1DI4 MinLayerEdgeBot, MaxLayerEdgeTop;
   Array2DI4 CellsOnEdge;
   Array1DI4 MinLayerCell, MaxLayerCell;
   Array2DReal ReconSlopeCt, ReconSlopeSa, DeltaZIncr, DeltaZMoment,
       DeltaZFixedP;
   Array1DReal TidalPotential, SelfAttractionLoading;
   PressureGradCentered CenteredPGrad;
   PressureGradFiniteVolume FiniteVolumePGrad;

   PressureGrad(const HorzMesh *Mesh, const VertCoord *VCoord)
       : CenteredPGrad(Mesh, VCoord), FiniteVolumePGrad(Mesh, VCoord) {}

   void computeReconSlopes(const Array2DReal &ConservTemp,
                           const Array2DReal &AbsSalinity,
                           const Array2DReal &PressureMid) const;
   void computeColumnScan(const Array2DReal &PressureMid,
                          const Array2DReal &PressureInterface,
                          const Array2DReal &GeomZInterface,
                          const Array2DReal &ConservTemp,
                          const Array2DReal &AbsSalinity,
                          const Eos *EqState) const;
};

#include "scan.inc"

} // namespace OMEGA

using namespace OMEGA;

static Array2DReal wrap2(const Real *Src, int N0, int N1) {
   Array2DReal A("a", N0, N1);
   for (int I = 0; I < N0 * N1; ++I)
      (*A.D)[I] = Src[I];
   return A;
}

extern "C" {

// Two-cell/one-edge friendly but general. Inputs (ICell,K) row-major with
// NLev layers (NLev+1 for interface arrays). MinLayerCell/MaxLayerCell
// 0-based. CellsOnEdge (NEdges,2). Outputs (IEdge,K): TendCentered,
// TendFiniteVolume (NLev; zero outside the edge's active layers),
// DeltaZFixedP (NLev+1). EdgeKDeep (NEdges) reports the anchor layer
// findLayerForPress returns for the deeper column (diagnostic; recomputed
// with the same call the scan makes). Returns 0.
int omega_pgrad(int NCells, int NEdges, int NLev, int NQuad,
                const Real *PressureMid, const Real *PressureInterface,
                const Real *GeomZInterface, const Real *SpecVol,
                const Real *SpecVolDCt, const Real *SpecVolDSa,
                const Real *SpecVolDP, const Real *ConservTemp,
                const Real *AbsSalinity, const int *MinLayerCell,
                const int *MaxLayerCell, const int *CellsOnEdge,
                const Real *DcEdge, Real *TendCentered, Real *TendFiniteVolume,
                Real *DeltaZFixedPOut, int *EdgeKDeep) {

   HorzMesh Mesh;
   Mesh.CellsOnEdge = Array2DI4("CellsOnEdge", NEdges, 2);
   Mesh.DcEdge      = Array1DReal("DcEdge", NEdges);
   VertCoord VC;
   VC.EdgeMask        = Array2DReal("EdgeMask", NEdges, NLev);
   VC.MinLayerEdgeBot = Array1DI4("MinLayerEdgeBot", NEdges);
   VC.MaxLayerEdgeTop = Array1DI4("MaxLayerEdgeTop", NEdges);
   Array1DI4 MinLC("MinLayerCell", NCells), MaxLC("MaxLayerCell", NCells);
   for (int C = 0; C < NCells; ++C) {
      MinLC(C) = MinLayerCell[C];
      MaxLC(C) = MaxLayerCell[C];
   }
   for (int E = 0; E < NEdges; ++E) {
      const int C0 = CellsOnEdge[2 * E], C1 = CellsOnEdge[2 * E + 1];
      Mesh.CellsOnEdge(E, 0) = C0;
      Mesh.CellsOnEdge(E, 1) = C1;
      Mesh.DcEdge(E)         = DcEdge[E];
      // VertCoord::minMaxLayerEdge / EdgeMask
      VC.MinLayerEdgeBot(E) = std::max(MinLC(C0), MinLC(C1));
      VC.MaxLayerEdgeTop(E) = std::min(MaxLC(C0), MaxLC(C1));
      for (int K = VC.MinLayerEdgeBot(E); K <= VC.MaxLayerEdgeTop(E); ++K)
         VC.EdgeMask(E, K) = 1.0;
   }

   PressureGrad PG(&Mesh, &VC);
   PG.NEdgesAll       = NEdges;
   PG.NCellsAll       = NCells;
   PG.NVertLayers     = NLev;
   PG.MinLayerEdgeBot = VC.MinLayerEdgeBot;
   PG.MaxLayerEdgeTop = VC.MaxLayerEdgeTop;
   PG.CellsOnEdge     = Mesh.CellsOnEdge;
   PG.MinLayerCell    = MinLC;
   PG.MaxLayerCell    = MaxLC;
   PG.ReconSlopeCt    = Array2DReal("ReconSlopeCt", NCells, NLev);
   PG.ReconSlopeSa    = Array2DReal("ReconSlopeSa", NCells, NLev);
   PG.DeltaZIncr      = Array2DReal("DeltaZIncr", NEdges, NLev);
   PG.DeltaZMoment    = Array2DReal("DeltaZMoment", NEdges, NLev);
   PG.DeltaZFixedP    = Array2DReal("DeltaZFixedP", NEdges, NLev + 1);
   PG.TidalPotential  = Array1DReal("TidalPotential", NCells);
   PG.SelfAttractionLoading = Array1DReal("SelfAttractionLoading", NCells);
   PG.CenteredPGrad.Enabled                = true;
   PG.FiniteVolumePGrad.Enabled            = true;
   PG.FiniteVolumePGrad.QuadraturePoints   = NQuad;

   const Array2DReal PM  = wrap2(PressureMid, NCells, NLev);
   const Array2DReal PI  = wrap2(PressureInterface, NCells, NLev + 1);
   const Array2DReal ZI  = wrap2(GeomZInterface, NCells, NLev + 1);
   const Array2DReal Ct  = wrap2(ConservTemp, NCells, NLev);
   const Array2DReal Sa  = wrap2(AbsSalinity, NCells, NLev);
   Eos EqState;
   EqState.SpecVol    = wrap2(SpecVol, NCells, NLev);
   EqState.SpecVolDCt = wrap2(SpecVolDCt, NCells, NLev);
   EqState.SpecVolDSa = wrap2(SpecVolDSa, NCells, NLev);
   EqState.SpecVolDP  = wrap2(SpecVolDP, NCells, NLev);

   Array2DReal TendC("TendC", NEdges, NLev), TendF("TendF", NEdges, NLev);

   // PressureGrad::computePressureGrad, both branches (VecLength == 1, so the
   // chunk index is the layer offset from MinLayerEdgeBot)
   for (int E = 0; E < NEdges; ++E) {
      const int KMin = PG.MinLayerEdgeBot(E), KMax = PG.MaxLayerEdgeTop(E);
      for (int KChunk = 0; KChunk < vertRangeChunked(KMin, KMax); ++KChunk)
         PG.CenteredPGrad(TendC, E, KChunk, PM, PI, ZI, PG.TidalPotential,
                          PG.SelfAttractionLoading, EqState.SpecVol);
   }
   PG.computeReconSlopes(Ct, Sa, PM);
   PG.computeColumnScan(PM, PI, ZI, Ct, Sa, &EqState);
   for (int E = 0; E < NEdges; ++E) {
      const int KMin = PG.MinLayerEdgeBot(E), KMax = PG.MaxLayerEdgeTop(E);
      for (int KChunk = 0; KChunk < vertRangeChunked(KMin, KMax); ++KChunk)
         PG.FiniteVolumePGrad(TendF, E, KChunk, PI, PG.DeltaZFixedP,
                              PG.DeltaZMoment, PG.TidalPotential,
                              PG.SelfAttractionLoading);
   }

   for (int I = 0; I < NEdges * NLev; ++I) {
      TendCentered[I]     = (*TendC.D)[I];
      TendFiniteVolume[I] = (*TendF.D)[I];
   }
   for (int I = 0; I < NEdges * (NLev + 1); ++I)
      DeltaZFixedPOut[I] = (*PG.DeltaZFixedP.D)[I];
   for (int E = 0; E < NEdges; ++E) {
      const int C0 = Mesh.CellsOnEdge(E, 0), C1 = Mesh.CellsOnEdge(E, 1);
      const int KBot = PG.MaxLayerEdgeTop(E);
      const Real F0 = PI(C0, KBot + 1), F1 = PI(C1, KBot + 1);
      const bool Shallow0 = F0 <= F1;
      const int IDeep     = Shallow0 ? C1 : C0;
      EdgeKDeep[E] = findLayerForPress(PI, IDeep, MinLC(IDeep), MaxLC(IDeep),
                                       Shallow0 ? F0 : F1, KBot);
   }
   return 0;
}
}
