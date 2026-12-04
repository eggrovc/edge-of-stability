# Mystic1412, eggrovc are the project collaborators. 
# Nichole Lin, Victor Cheng


# Nichole Lin: 
  - Did the GELU vs Tanh activation function implementation, testing, reporting. 
  - src/archs.py: added GELU activation functionality
  - plotgelu.py: Plots both tanh and GELU activation function training loss, sharpness and accuracy using results data. 
# Victor Cheng: 
  - Did the L2 regularization implementation, testing, and reporting.
  - src/gd.py: Added three sets of regularization strengths per gradient descent iteration.
  - l2results.py: Calculates using the eigenvalues from results data on when the edge of stability threshold is crossed given the learning rate is 0.01.
