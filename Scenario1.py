from FourRooms import FourRooms
import numpy
import random
import sys

def main():
    isStochastic = False

    if len(sys.argv) == 2 and sys.argv[1] == "-stochastic":
        isStochastic = True

    if isStochastic:
        print("Using stochastic behaviour.")
    else:
        print("Using non-stochastic behaviour.")

    # Create FourRooms Object
    fourRoomsObj = FourRooms('simple', isStochastic)

    gridTypes = ('EMPTY', 'RED', 'GREEN', 'BLUE')
    actions = ('UP', 'DOWN', 'LEFT', 'RIGHT')

    learningRate = 0.05
    discountFactor = 0.95
    explorationRate = 0.2
    numEpochs = 10000

    qTable = numpy.zeros((13 * 13, len(actions)))

    def positionToState(position: tuple[int, int]) -> int:
        return position[0] + (position[1] * 13)

    print('Agent starts at: {0}'.format(fourRoomsObj.getPosition()))

    for epoch in range(numEpochs):
        fourRoomsObj.newEpoch() # Start a new learning epoch
        state = positionToState(fourRoomsObj.getPosition())
        isTerminal = False

        while not isTerminal:
            if (random.random() > explorationRate) and (numpy.all(qTable[state]) != 0):
                action = numpy.argmax(qTable[state])
            else:
                action = random.randint(0, (len(actions) - 1))

            gridType, newPos, packagesRemaining, isTerminal = fourRoomsObj.takeAction(action)
            print("Agent took {0} action and moved to {1} of type {2}".format (actions[action], newPos, gridTypes[gridType]))

            if isTerminal:
                reward = 1
            else:
                reward = 0

            nextState = positionToState(newPos)

            prediction = qTable[state, action]
            target = reward + (discountFactor * numpy.max(qTable[nextState]))
            qTable[state, action] += learningRate * (target - prediction)

            state = nextState

        print("Finished epoch {0}".format(epoch + 1))

    # Show Path
    fourRoomsObj.showPath(-1)

if __name__ == "__main__":
    main()
