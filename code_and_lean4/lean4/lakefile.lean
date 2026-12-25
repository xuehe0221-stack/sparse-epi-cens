import Lake
open Lake DSL

package «epistasis_track1» where
  leanOptions := #[
    ⟨`autoImplicit, false⟩
  ]

-- Self-contained RealSpec formalization: zero Mathlib dependency.
@[default_target]
lean_lib «EpistasisTrack1Verified» where
