
function maxmindp_genetic(
    runS::RunSettings,
    gaS::GeneticSettings;
    fitF=DispersionProblems.calculateMinSumdp,
    partFitF=DispersionProblems.calculateSumdp
)
    # Initializing values and functions for later use
    n, _ = size(runS.minDists)
    stats = zeros((n, runS.numberOfIterations))
    avgFit = zeros((n, runS.numberOfIterations))
    numberOfPoints, _ = size(runS.minDists)
    calcFitness(x) = maximum(fitF(x, runS.minDists))
    runMutation(x) =
        rand() < gaS.mutationRate ? gaS.mutationAlg(numberOfPoints, x, runS.minDists, partFitF) : x
    runCrossover(left, right) = gaS.crossoverAlg(left, right, runS.minDists, partFitF)

    chromosomes = gaS.initAlg(gaS.populationSize, runS.k, runS.minDists)



    # Initializing global maximum as one of the given chromosome
    maxVal = calcFitness(chromosomes[1])
    maxVec = copy(chromosomes[1])

    # Initializing logging
    logs = []

    fitness = collect(map(calcFitness, chromosomes))
    for i = 1:runS.numberOfIterations
        oldC = deepcopy(chromosomes)

        # Creating p_c% new individuals with the crossover
        # operator, choosing parents based on fitness.
        newChromosomes = [
            gaS.crossoverSelAlg(chromosomes, fitness, runCrossover) for
            _ = 1:Int(ceil(gaS.populationSize*gaS.crossoverRate))
        ]
        newFitness = collect(map(calcFitness, newChromosomes)) #TODO: FIX this and test!!!!

        @show minimum(fitness), maximum(newFitness)


        # Add them to the chromosome pool
        append!(chromosomes, newChromosomes)
        append!(fitness, newFitness)

        if oldC != chromosomes[1:(end-length(newChromosomes))]
            @show "WHAAAT"
        end

        # Mutating individuals
        chromosomes = collect(map(runMutation, chromosomes))

        # Recalculating fitness for new individuals
        fitness = collect(map(calcFitness, chromosomes))

        @show minimum(fitness[1:length(oldC)]), maximum(fitness[(length(oldC)+1):end])

        if runS.logging != ""
            for (chr, fit) in zip(chromosomes, fitness)
                for node in chr
                    stats[node, i] += 1
                    avgFit[node, i] += fit
                end
            end
        end

        # Sorting fitness scores
        fitnessSorted = sortperm(fitness, rev=true)

        fitnessMaxVal = deepcopy(fitness[fitnessSorted[1]])
        fitnessMaxVec = deepcopy(chromosomes[fitnessSorted[1]])


        # Choosing the elit
        elitNumber = Int(ceil(gaS.populationSize * gaS.elitRate))
        elitChromosomes = deepcopy(chromosomes[fitnessSorted[1:elitNumber]])
        elitFitness = copy(fitness[fitnessSorted[1:elitNumber]])


        # Choosing the rest randomly from the others
        restNumber = gaS.populationSize - elitNumber
        restIds = [rand(fitnessSorted[(elitNumber+1):end]) for _ = 1:restNumber]
        restChromosomes = map(x -> copy(chromosomes[x]), restIds)
        restFitness = map(x -> fitness[x], restIds)



        #= Choosing the rest with diversity in mind 
        restNumber = gaS.populationSize - elitNumber
        avgDifferentNodes = [
            mean(
                [length(chromosomes[i]) - count(chromosomes[i] .∈ j) for j in elitChromosomes]
            )
            for i in fitnessSorted[(elitNumber+1):end]
        ]
        sortedAvgDiff = sortperm(avgDifferentNodes, rev=true)
        restIds = fitnessSorted[elitNumber .+ sortedAvgDiff][1:restNumber]
        restChromosomes = map(x -> copy(chromosomes[x]), restIds)
        restFitness = map(x -> fitness[x], restIds)
=#

        chromosomes = vcat(elitChromosomes, restChromosomes)
        fitness = vcat(elitFitness, restFitness)



        if fitnessMaxVal > maxVal
            maxVec = deepcopy(fitnessMaxVec)
            maxVal = deepcopy(fitnessMaxVal)
        end

        if runS.logging != ""
            logRow = stats[:, i][:]
            append!(logRow, avgFit[:, i][:] ./ stats[:, i][:])
            append!(logRow, [i, maxVal])
            append!(logRow, sort(maxVec))
            push!(logs, logRow)
        end
    end


    maxVec, maxVal, logs
end