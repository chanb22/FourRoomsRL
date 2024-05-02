# Scenario 3 - collect 3 packages in a particular order (rgb)
# CSC3022F ML Assignment 2
# Channing Bellamy (BLLCHA013)
# 2 May 2024

from FourRooms import FourRooms
import numpy
import random
import sys

def main():
    isStochastic = False # Default to not being stochastic

    # Check command line args for the stochastic parameter
    if len(sys.argv) == 2 and sys.argv[1] == "-stochastic":
        isStochastic = True

    # Inform user which behavior will be used
    if isStochastic:
        print("Using stochastic behaviour.")
    else:
        print("Using non-stochastic behaviour.")

    # Create FourRooms Object (rgb for Scenario3, pass stochastic value)
    fourRoomsObj = FourRooms('rgb', isStochastic)

    # Tuples containing all the grid types and valid actions
    actions = ('UP', 'DOWN', 'LEFT', 'RIGHT')

    # Parameters for RL Q-learning algorithm
    learningRate = 0.2 # Alpha - higher means faster convergence at expense of instability
    discountFactor = 0.8 # Gamma - higher prefers long-term reward, lower prefers short-term reward
    explorationRate = 0.2 # Epsilon - higher means more exploration and less exploitation (decay is not used)
    numEpochs = 500 # Higher can result in better quality learning at expense of longer learning times

    # Initialize Q-table with all zeros
    qTable = numpy.zeros((13 * 13, len(actions))) # Total number of (13 * 13) = 169 states in the table, 4 actions (UP, DOWN, LEFT, RIGHT)

    # Function to convert position tuple to state integer
    def positionToState(position: tuple[int, int]) -> int:
        # position[0] = x, position[1] = y for (x, y) co-ordinates
        return position[0] + (position[1] * 13) # Scale y-coordinate using number of rows (13)

    print('Agent starts at: {0}'.format(fourRoomsObj.getPosition()))

    # Main loop for reinforcement learning
    for epoch in range(numEpochs):
        fourRoomsObj.newEpoch() # Start a new learning epoch
        state = positionToState(fourRoomsObj.getPosition()) # Get the current state
        isTerminal = False
        packagesCollected = []

        # Loop and learn in this epoch until terminal condition reached
        while not isTerminal:
            # Decide which action to take (UP, DOWN, LEFT, or RIGHT)
            # Balance exploration/exploitation according to explorationRate
            # Don't exploit if the exploitation knowledge for the current state is useless (all actions = 0), explore instead
            if (random.random() > explorationRate) and not (numpy.all(qTable[state]) == 0):
                action = numpy.argmax(qTable[state]) # Exploit knowledge (choose what it thinks is the best action)
            else:
                action = random.randint(0, (len(actions) - 1)) # Explore instead (take random action)

            gridType, newPos, packagesRemaining, isTerminal = fourRoomsObj.takeAction(action) # Perform the action

            if isTerminal and (packagesRemaining == 0):
                reward = 1 # result success, give reward for reinforcement learning
            elif (gridType > 0) and not (gridType in packagesCollected) and not isTerminal:
                reward = 0.1 # collected package that we haven't collected before, small reward since we are not completely done yet
                packagesCollected.append(gridType) # remember that we collected this package so we don't reward for it again
            else:
                reward = 0 # result fail, don't reward

            nextState = positionToState(newPos) # get our new position state

            # Update the Q-table
            prediction = qTable[state, action] # Get prediction
            target = reward + (discountFactor * numpy.max(qTable[nextState])) # Bellman-ford equation using reward and discount factor (gamma)
            qTable[state, action] += learningRate * (target - prediction) # Propagate back (allows for learning a path to find the package)

            state = nextState # update the state to the new current state

        print("Finished epoch {0} of {1}".format(epoch + 1, numEpochs))

    # Show Path
    fourRoomsObj.showPath(-1)

if __name__ == "__main__":
    main()
