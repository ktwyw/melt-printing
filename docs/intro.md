# Printing Molten Plastic — Learning by Computing

A filament printer builds a part by pushing a plastic filament into a heated block, forcing the melt through a nozzle a few tenths of a millimetre wide, and laying it down as a thin road on the layer below. It is a small extrusion line: a solid feed, a heated barrel, a die, and a product that must cool and bond. This book shows how to compute what happens at each step, one question per chapter.

Every chapter is an executed Jupyter notebook. It sets one engineering question, builds one model that answers it, derives the model in full and checks it against something independent: an exact solution, a converged series or a more complete numerical solution. The numbers in the text are the numbers the notebook prints. A small Python package, `meltprint`, holds the functions that the chapters build, so that later chapters can reuse them.

## How to read the book

The chapters reuse the same example: a PLA filament 1.75 mm in diameter printed through a nozzle with a 0.4 mm orifice. The melt and printer parameters are **assumed**, typical of desktop printing, and are stated where they are used.

- **Part I, The hot end:** the force needed to push the melt through the nozzle, how fast the filament can be melted, and which limit sets the print speed.
- **Part II, The road:** the shape of the deposited road, swelling and drawing as the melt leaves the nozzle, and how fast a road cools.
- **Part III, The printed part:** when the layers weld, why printed parts warp, and a closing project against published measurements.

Each chapter ends with four exercises. The solutions are executed notebooks too.

## Chapters

1. [How much force does it take to print?](../notebooks/part1_hotend/01_force.ipynb)
2. [How fast can the hot end melt the filament?](../notebooks/part1_hotend/02_melting.ipynb)
3. [What happens when melting and flow overlap?](../notebooks/part1_hotend/03_contact.ipynb)
4. [Which limit sets the print speed?](../notebooks/part1_hotend/04_speed.ipynb)
5. [How close can the nozzle be to the layer below?](../notebooks/part2_road/05_road.ipynb)
6. [How much does the strand swell, and how far can it be drawn?](../notebooks/part2_road/06_strand.ipynb)
7. [How fast does a road cool?](../notebooks/part2_road/07_cooling.ipynb)
8. [How well do the layers weld?](../notebooks/part3_part/08_welding.ipynb)
9. [Why do printed parts warp?](../notebooks/part3_part/09_warping.ipynb)
10. [Project: the book against three experiments](../notebooks/part3_part/10_project.ipynb)

See also the [notation](notation.md) and the [references](references.md). A companion book on extrusion through flat dies is [Coat-Hanger Sheet Dies](https://github.com/ktwyw/sheet-die-design).
