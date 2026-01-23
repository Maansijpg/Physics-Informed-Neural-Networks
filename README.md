Physics-Informed Neural Network (PINN) for 1D Wave Equation
Project Overview
This project implements a Physics-Informed Neural Network (PINN) using PyTorch to solve the 1D Wave Equation without using labeled training data.
Instead of traditional numerical solvers, the neural network is trained by minimizing the physics residual, initial condition loss, and boundary condition loss.
This demonstrates how deep learning can be combined with physical laws to solve partial differential equations.

Governing Equation
The 1D Wave Equation is given by:
Ut + UUx = VUxx

PINN Approach
The neural network learns the solution by enforcing:
Physics Constraint (PDE Loss)
Residual:
R = Utt = c^2 * Uxx
 
Loss = MSE(R)

Initial Condition
At time 
u(x,0) = sin(pi*x)

Boundary Conditions
u(0,t) = 0     u(1,t) = 0

Total Loss Function

L=Loss+LIC +LBC

Network Architecture
	•	Fully connected neural network
	•	Input: (x, t)
	•	Output: u(x,t)
	•	Activation: Tanh
	•	Optimizer: Adam

Results
The trained model predicts the wave displacement at different time snapshots and produces smooth physically consistent solutions.
A sample prediction is visualized at:
t = 0.5

Technologies Used
	•	Python
	•	PyTorch
	•	NumPy
	•	Matplotlib

How To Run
	1	Install dependencies:

		pip install torch numpy matplotlib

	2 Run the notebook:

		burgers_equation_PINN.ipynb.ipynb

Learning Outcome
This project helped me understand:
	•	Physics-informed loss formulation
	•	Automatic differentiation using PyTorch
	•	PDE-constrained neural network training
	•	Scientific machine learning workflow
 
Author
	Maansi BR
