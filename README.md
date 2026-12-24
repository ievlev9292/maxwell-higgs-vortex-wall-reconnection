# Vortex–wall reconnection and the fate of magnetic flux

Companion calculations for *Vortex–wall reconnection and the fate of magnetic flux in a degenerate Maxwell–Higgs theory*. A winding contour can disappear while nearly all the original magnetic flux is still in the core region. Figures 7 and 8 measure these two effects separately.

## Redraw the figures and check the tables

Run the commands below from the repository root with Python 3.12. The reference environment used CPython 3.12.16 on Windows x64, CPU double precision and the versions in [requirements.txt](requirements.txt). A typical setup in a fresh Python environment is `python -m pip install -r requirements.txt`. Use Python with assertions enabled.

~~~sh
python reproduce.py --out artifacts
python calculations/collision_validation/audit_seed_window_flux.py artifacts
python test_reproduction.py artifacts
~~~

The first command checks the input [hashes](SHA256SUMS), redraws six figures from the compact data, writes two CSV tables and records numerical and file checks. The second integrates each radial seed over the fraction of every ring in the rectangle. This gives an independent check on the initial flux prepared with Cartesian links. The last command checks the results. Use a fresh output directory each time. A short test without the separate integral is `python test_reproduction.py artifacts --skip-seed`.

For all nine figures in one pass, run `python reproduce.py --out all_figures --pdflatex pdflatex`. Supply a quoted absolute path in place of the last argument if needed. The three vector diagrams use pdfLaTeX, TikZ and the standalone class. The plot and table commands work without TeX. The PDF creation timestamps can change. Compare the rendered figures and numerical records when comparing builds.

| Figure or table | Stable name | Input and calculation |
|---|---|---|
| 1 | `phase_isolated` | Unit vortex in the regular gauge, from `radial/n1.npz` and `unit.json` |
| 2 | `phase_separated` | Unit vortex and a boosted planar wall at axial gap 14, using the same radial seed |
| 3 | `interfaces` | London matching geometries in [diagrams](diagrams) |
| 4 | `wall_frame_notation` | Simultaneous wall-frame section of the moving half-height vortex rim |
| 5 | `local_opening` | Four axial cuts `axis_*.npz` and the barrier history `opening.json` |
| 6 | `oriented_contours` | Orientation of the wall arc and the closed loop through attachment |
| 7 | `collision_matched` | Four complex field crops, gauge links and wall traces in `frame_*.npz` |
| 8 | `flux_history` | Fixed square from `wide.json` and translated maximum from `scan.json` |
| 9 | `fermion_edge` | Radial matching roots in `edge.json` |
| 1, circulation jump | `jump.csv` | One-step brackets, loop flux and measured jumps from `pinch.json` |
| 2, box flux | `box_flux.csv` | Grouped initial flux range from 39 histories in `history.json` |

Use `python reproduce.py --only flux_history --out one_plot` with any of the six plot names, `--only tables` for both tables, or `--only diagrams --pdflatex pdflatex` for all three drawings. The data paths above are relative to [data](data). The names in [plots.py](plots.py) remain stable if a figure is renumbered.

### What to compare

- `checks.json` reports winding controls +1, +1, −1, a unit half-height radius of 1.269431819 and one detached loop at time 4. The other plotted frames at 6, 14 and 28 have none. The rectangle check compares the oriented link sum with the plaquette sum to 2 × 10⁻¹².
- At grid spacing 0.1, the last loop contains 6.9269 flux quanta. Subtracting this number from the winding 8 gives 1.0731 turns. The measured change across the finite time step is 1.0659 turns. The test checks each number separately.
- At time 28, the most favorable translated square contains 20.15 flux units. The Cauchy–Schwarz bound for any region of that area is 47.41. The total box flux is 16π. Figure 8 divides both plotted curves by 16π.
- `flux_check.json` checks all 17,382 time and flux pairs. The largest drift is below 1.37 × 10⁻¹⁴ quanta. The radial check allows an absolute difference of 2 × 10⁻⁶ quanta per rectangle. A box containing only part of a large vortex carries a fraction of the infinite-plane flux.

## Conventions and collision inputs

The evolution uses temporal gauge, m = g = e = 1, positive orientation dx ∧ dz and B = ∂ₓA_z − ∂_zAₓ. One flux quantum is 2π. The scalar is on vertices. Gauge potentials are on links. The perimeter scalar and tangential gauge links are fixed. Adjacent normal links evolve. There is no damping or Gauss projection. Signals reflected by the outer boundary limit late-time interpretations.

In the simulation frame the vortex starts at rest, the wall moves toward positive x and the initial axial gap is 4. Figure 4 instead uses the wall rest frame, where the vortex moves to the left. Half height means squared scalar modulus divided by its Higgs value squared equals 1/2. The reformation search also uses 1/4 and 3/4. The cropped large-winding calculation follows local opening. The complete-core simulations supply the circulation and flux data.

| Case | Winding | Speed | x interval | Half extent in z | Spacing | Actual time step | End time |
|---|---:|---:|---|---:|---:|---:|---:|
| coarse | 8 | 0.7 | [−42,60] | 48 | 0.3 | 28/373 | 28 |
| fine | 8 | 0.7 | [−42,60] | 48 | 0.2 | 0.05 | 28 |
| wide | 8 | 0.7 | [−50,70] | 60 | 0.2 | 0.05 | 28 |
| event | 8 | 0.7 | [−18,42] | 30 | 0.1 | 0.025 | 4.5 |
| opening | 2048 | 0.3 | [−14,20] | 12 | 0.025 | 0.003125 | 7.5 |

[The five cases](data/cases.json) specify the arguments to the solver. The opening case uses the defaults for gap, speed and time step factor. The solver rounds the number of steps to reach the final time exactly and rounds sampling intervals to whole steps. Use recorded times in the output. The event grid resolves only the early change of connectivity. The wide box supplies the late-time plots.

## Recompute a collision

These calculations require considerably more memory, disk space and time than redrawing the plots. Inspect `python run_case.py wide --dry-run` first. A short eight-step example is `python run_history.py 35`. Check the energy and Gauss diagnostics in the resulting `measurements.json`. To run the five principal calculations sequentially and remeasure the observables, use the following commands. Named cases require a fresh destination under `calculations/collision_validation/output/`. The analysis commands also create new files.

~~~sh
python run_case.py coarse
python run_case.py fine
python run_case.py wide
python run_case.py event
python run_case.py opening
python calculations/collision_validation/measure_wall_phase.py profiles.json calculations/collision_validation/output/coarse calculations/collision_validation/output/fine calculations/collision_validation/output/wide --wide wide
python calculations/collision_validation/check_wall_phase_pinch.py pinch.json calculations/collision_validation/output/coarse calculations/collision_validation/output/fine calculations/collision_validation/output/event
python calculations/collision_validation/verify_wall_phase.py profiles.json pinch.json calculations/collision_validation/output/fine/state_t0006.000.npz verification.json
python calculations/collision_validation/scan_reformation.py scan.json calculations/collision_validation/output/wide
python extract.py calculations/collision_validation/output/wide calculations/collision_validation/output/opening profiles.json scan.json reduced --pinch pinch.json
python reproduce.py --reduced reduced --out refreshed
python test_reproduction.py refreshed --skip-seed
~~~

The fresh extraction supplies Figures 5, 7, 8 and Table 1. Other outputs still use the compact reference inputs. The verification includes a gauge transformation, variation of the threshold, changes of grid and box, and a comparison of all six arrays after restart. The snapshot hashes in `data/states.json` identify the parent states used for the distributed field crops. Raw time evolutions are generated locally. Only the crops and measurements needed to make the plots and tables are distributed.

## Other calculations

**Radial profiles and coupling dependence.** Run `python benchmark_profiles.py` to solve 19 boundary value problems with a planar initial guess and recompute the fixed-flux energy terms. The solver checks residuals against 2.01 × 10⁻¹⁰. The script compares the total and magnetic energy remainders, half-height radius and neutral fraction with [reference values](data/couplings.json) to absolute tolerances 10⁻⁷, 10⁻⁶, 10⁻⁶ and 10⁻⁸, respectively. The original profiles used for those values were unavailable. The benchmark tests agreement of observables using newly computed profiles. Its `comparison.json` records the differences.

~~~sh
python calculations/profiles/prepare_unit_winding.py unit
python calculations/profiles/check_foundations.py
python calculations/profiles/generate_boundary_layer_profiles.py --n 512 2048 8192 32768 --seed planar --depth 12 18 24
python calculations/bag_modes/check_subleading_bag_energy.py
python calculations/bag_modes/check_radial_modes_matching.py --profile data/radial/n512.npz --n 512 --controls-only
python calculations/bag_modes/check_first_scalar_correction.py
~~~

The foundation solver covers windings 8, 32 and 128. Removing `--controls-only` from the radial matching command runs the mode search. Most helper scripts create timestamped output folders beneath the relevant calculation directory. In the commands below replace `BAG_ID` and `PLANAR_ID` by the directory names printed by the first scalar correction and the matching second-order planar run, respectively.

**Opening time and finite-radius correction.** The first planar command samples the gap dependence. The next uses the same spatial stencil and time interval as the two-dimensional opening calculation.

~~~sh
python calculations/collision_validation/check_planar_contact.py --h 0.025 --gaps 3.9 4 4.1 --speed 0.3 --t-final 7.5
python calculations/collision_validation/check_planar_contact.py --space-order 2 --xmin -14 --xmax 20 --h 0.025 --gaps 4 --t-final 7.5 --diagnostic-interval 0.003125
python calculations/collision_validation/check_contact_event_sampling.py --contact calculations/collision_validation/output/opening --planar calculations/collision_validation/output/PLANAR_ID
python calculations/collision_validation/check_planar_first_correction.py --profile-correction calculations/bag_modes/output/BAG_ID/first_correction.npz --h 0.025 --dy 0.025 --ymax 2.5 --t-final 8
~~~

The two compact inputs in `data/contact` retain only the central column and the separate central diagnostic for histories 33 and 34. They let you check the winding-8192 example in Appendix D using the second-order planar run at spacing 0.025 above. Generate the additional run at 0.05 and substitute its output directory name for `COARSER_ID`.

~~~sh
python calculations/collision_validation/check_planar_contact.py --space-order 2 --xmin -14 --xmax 20 --h 0.05 --gaps 4 --t-final 7.5 --diagnostic-interval 0.00625
python calculations/collision_validation/check_contact_event_sampling.py --expected-n 8192 --contact data/contact/33 data/contact/34 --planar calculations/collision_validation/output/COARSER_ID calculations/collision_validation/output/PLANAR_ID
~~~

At half height the two results for the radius times the difference in opening times are 4.25220 and 4.24345. The separately computed first correction gives 4.23872. Subsampling at intervals of 0.025 changes the finer result by up to 0.0261. The returned `qhalf_sampling_target_passed` is therefore false. A 0.001 tolerance for this coefficient requires finer sampling.

**Supersymmetric partners, lattice controls and spectra.** The last command uses the coarse and fine states from the main calculations and writes `paired_current.json` under `calculations/collision_validation/`.

~~~sh
python calculations/collision_validation/check_lattice.py
python calculations/collision_validation/check_neutral_lattice.py
python calculations/collision_validation/check_planar_neutral_response.py --h 0.05 0.025 --dy 0.05
python calculations/susy_completion/check_n2_real_blocks.py
python calculations/susy_completion/check_fermion_collocation.py --controls
python calculations/susy_completion/check_fermion_edge_subleading.py
python calculations/susy_completion/check_neutral_spectrum.py --n 8 512 2048 8192 32768 --ell 0 --h 0.05 --modes 4
python calculations/collision_validation/measure_fast_paired_current.py
~~~

**The 39 flux histories.** Each [history](data/history.json) gives the sample pairs, box, nominal winding and digest of the original measurement file. Match the integer index to [the input list](data/history_cases.json). Use `python run_history.py 10 --dry-run` to inspect a single selection. Cases 2 and 3 are the wall and vortex controls. Case 10 is the frozen neutral control. The neutral solver reads the five regenerated radial eigenmode files in `data/modes/`. Both the archived and regenerated frequencies are listed. The largest absolute shift is 6.7 × 10⁻⁷. Regenerated radial and neutral seeds can differ slightly from the original inputs. Table 2 always uses the archived time series. Repeating a case leaves those records unchanged.
