# Code material for the Finite Element Method

This repository contains the python code to run the simulations I ran for the presentation on Finite element method at APEX Math, Chișinău on 07/08/2026.

[![Static Badge](https://img.shields.io/badge/-🖵_Slides-0078D4?style=flat)](https://thomas-saigre.github.io/assets/files/talks/2026apex.pdf)



### Compute the solution

```bash
python3 fem_square_dirichlet.py
```

Run the finite element problem to get a numerical solution to the problem

$$\begin{cases}-\Delta u = 0\quad \text{in } \Omega\\ u = 0 \quad \text{on }\partial \Omega \end{cases}$$

You can play with the problem solved by calling the function `solve_and_plot` with different value of `f` and `g`

<img src="./fem_solution.png" alt="Example of solution" width="300"/>



### Run convergence study

The script `convergence_study.py` compute the error on the numerical solution, compared to $u_\text{exact} = \sin(\pi x)\sin(\pi y)$, solution of the problem


$$\begin{cases}-\Delta u = 2\pi^2\sin(\pi x)\sin(\pi y)\quad \text{in } \Omega\\ u = 0 \quad \text{on }\partial \Omega \end{cases}$$


<img src="./convergence_study.png" alt="Result of convergence" width="300"/>


Finally, the script `live_convergence_animation.py` generate an animated GIF of the solution and the error for various size of meshes.

![Example of solution](./convergence_animation.gif)



### Further reading

You can pick an eye on the publication we made about the application in ophthalmology I presented ;)

[![Static Badge](https://img.shields.io/badge/HAL-blue?style=flat&logo=HAL)](https://hal.science/hal-04918559)
