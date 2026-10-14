# GA algorithm that changes the crossover algorithm after the first third of the iterations.

function mutation_less_used(n, v, _minDists, _partFitF, stats, repeat)
    for _ in 1:repeat
        #sumDps = [stats[x] for x in v]

        toChange = rand(1:length(v))


        statsInvert = ((maximum(stats) + 1) .- stats)
        statsInvert ./= sum(statsInvert)
        # @show stats

        new = sample(statsInvert)
        i = 1
        while new ∈ v && i < 100
            new = sample(statsInvert)
        end

        if i == 100
            return v
        end

        v[toChange] = new

    end

    v
end

function mutation_avg_fit(n, v, _minDists, _partFitF, avgFit, repeat)
    for _ in 1:repeat
        #sumDps = [avgFit[x] for x in v]

        #toChange = argmax(sumDps)
        toChange = rand(1:length(v))


        avgFitCopy = deepcopy(avgFit)
        avgFitCopy ./= sum(avgFit)

        new = sample(avgFitCopy)
        i = 1
        while new ∈ v && i < 100
            new = sample(avgFitCopy)
        end

        if i == 100
            return v
        end

        v[toChange] = new

    end

    v
end

function three_obj(
    runS::RunSettings,
    gaS::GeneticSettings;
    fitF=DispersionProblems.calculateMinSumdp,
    partFitF=DispersionProblems.calculateSumdp,
    repeat=3
)
    # Initializing values and functions for later use
    n, _ = size(runS.minDists)
    stats = zeros((n, runS.numberOfIterations))
    avgFit = zeros((n, runS.numberOfIterations))
    numberOfPoints, _ = size(runS.minDists)
    calcFitness(x) = maximum(fitF(x, runS.minDists))
    runMutation(x, i, stats, avgFit) =
        rand() < gaS.mutationRate ? (
            i % 100 < 70 ? gaS.mutationAlg(numberOfPoints, x, runS.minDists, partFitF) :
            (i % 100 < 85 ? mutation_less_used(numberOfPoints, x, runS.minDists, partFitF, sum(stats[:, 1:i], dims=2)[:], repeat) :
             mutation_avg_fit(numberOfPoints, x, runS.minDists, partFitF, mean(stats[:, 1:i], dims=2)[:], repeat))
        ) : x
    runCrossover(left, right) = gaS.crossoverAlg(left, right, runS.minDists, partFitF)

    chromosomes = gaS.initAlg(gaS.populationSize, runS.k, runS.minDists)



    # Initializing global maximum as one of the given chromosome
    maxVal = calcFitness(chromosomes[1])
    maxVec = copy(chromosomes[1])

    # Initializing logging
    logs = []

    fitness = collect(map(calcFitness, chromosomes))
    for i = 1:runS.numberOfIterations
        # Creating p_c% new individuals with the crossover
        # operator, choosing parents based on fitness.
        newChromosomes = [
            gaS.crossoverSelAlg(chromosomes, fitness, runCrossover) for
            _ = 1:Int(ceil(gaS.populationSize*gaS.crossoverRate))
        ]
        newFitness = collect(map(calcFitness, newChromosomes)) #TODO: FIX this and test!!!!

        # Add them to the chromosome pool
        append!(chromosomes, newChromosomes)
        append!(fitness, newFitness)

        # Mutating individuals
        chromosomes = collect(map(x -> runMutation(x, i, stats, avgFit), chromosomes))

        # Recalculating fitness for new individuals
        fitness = collect(map(calcFitness, chromosomes))


        for (chr, fit) in zip(chromosomes, fitness)
            for node in chr
                stats[node, i] += 1
                avgFit[node, i] += fit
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

        #=
        # Choosing the rest randomly from the others
        restNumber = gaS.populationSize - elitNumber
        restIds = [rand(fitnessSorted[elitNumber+1:end]) for _ = 1:restNumber]
        restChromosomes = map(x -> copy(chromosomes[x]), restIds)
        restFitness = map(x -> fitness[x], restIds)

        =#

        # Choosing the rest with diversity in mind 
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