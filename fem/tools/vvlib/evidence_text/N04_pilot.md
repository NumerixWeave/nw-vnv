# N04 pilot: {title}

{head}

![One element under reversed loading and its stress path](picture.jpg)

*Illustration rendered from a simulation of this case. The deformation is enlarged.*

## The problem

One cube-shaped element is stretched to {peak} % strain, brought back to its first length, and compressed by the same amount. Its sides are free to move. The material yields at {Y} MPa and then hardens slowly (Young's modulus {E} GPa, hardening modulus {H} GPa). Stress and plastic strain are judged at the three points where the loading turns or ends. The slope at the start of unloading is judged as well.

This is a test of the material model known as J2 plasticity, in which yielding depends on the shear part of the stress only.

## The reference

For one direction of loading the exact stress and plastic strain follow from a short formula, evaluated by `tools/reference.py`. No published benchmark is used. The path was chosen by this project.

## Results

{results}

The slope at the start of unloading is {slope} GPa, equal to Young's modulus with an error of {slope_error} % (limit {slope_limit}).

![Stress against strain with the exact path, and the errors divided by their limits](figure.png)

The left panel shows the exact path as a line and the solver at the three judged points. The errors are at the level of rounding and of the solver tolerance. That is expected, because the formula in the solver is exact for this loading.

## What is not covered

* This is a pilot for case N04 and does not carry that name. N04 itself needs the loading paths and tables of a NAFEMS report (P06), which are not in hand.
* Loading in several directions at once.
* More than one element.
* Quantities of the case that the evaluation could not compute:
{not_computed}

## How to repeat

{repeat}

{rebuild}

## Files

{files}
