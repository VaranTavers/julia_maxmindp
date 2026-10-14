
using JSON

struct Individual
    id
    parents
    chromosome
    fitness
    iteration
end

struct Iteration
    individuals
    iterBestId
    maxVal
    maxVec
    nodePresence
    nodeAvgFit
end

function calcFitnessIndividual(individual, cF)
    Individual(
        individual.id,
        individual.parents,
        individual.chromosome,
        cF(individual.chromosome),
        individual.iteration
    )
end

function advanceIteration(individual)
    Individual(
        individual.id,
        individual.parents,
        individual.chromosome,
        individual.fitness,
        individual.iteration+1
    )
end

function runMutationIndividual(individual, rM)
    Individual(
        individual.id,
        individual.parents,
        rM(individual.chromosome),
        nothing,
        individual.iteration
    )
end

function initializeIndividuals(chromosomes)
    [
        Individual(
            i,
            nothing,
            c,
            nothing,
            0
        )
        for (i, c) in enumerate(chromosomes)
    ]
end

function randomCrossover(individuals, id, iter, crossAlg; forceSeparate=true)
    l = length(individuals)

    c1 = rand(1:l)
    c2 = rand(1:l)

    if forceSeparate
        if l == 1
            @show "Not enough population"
            return deepcopy(individuals[1])
        end
        while c1 == c2
            c2 = rand(1:l)
        end
    end


    Individual(
        id,
        (individuals[c1].id, individuals[c2].id),
        crossAlg(
            individuals[c1].chromosome,
            individuals[c2].chromosome
        ),
        nothing,
        iter
    )

end

function maxmindp_genetic_heavy_logging(
    runS::RunSettings,
    gaS::GeneticSettings;
    fitF=DispersionProblems.calculateMinSumdp,
    partFitF=DispersionProblems.calculateSumdp
)
    # Initializing values and functions for later use

    numberOfNewIndividualsPerCrossover = Int(ceil(gaS.populationSize*gaS.crossoverRate))

    historyByIndividual = [[] for _ in 1:(gaS.populationSize+runS.numberOfIterations*numberOfNewIndividualsPerCrossover)]
    historyByIterations = []

    n, _ = size(runS.minDists)
    stats = zeros((n, runS.numberOfIterations))
    avgFit = zeros((n, runS.numberOfIterations))
    numberOfPoints, _ = size(runS.minDists)
    calcFitness(x) = maximum(fitF(x, runS.minDists))
    runMutation(x) =
        rand() < gaS.mutationRate ? gaS.mutationAlg(numberOfPoints, x, runS.minDists, partFitF) : x
    runCrossover(left, right) = gaS.crossoverAlg(left, right, runS.minDists, partFitF)

    individuals = initializeIndividuals(gaS.initAlg(gaS.populationSize, runS.k, runS.minDists))


    # Initializing logging
    logs = []

    individuals = [calcFitnessIndividual(c, calcFitness) for c in individuals]
    # Initializing global maximum as one of the given chromosome
    maxVal = individuals[1].fitness
    maxVec = copy(individuals[1].chromosome)

    for i in 1:gaS.populationSize
        push!(historyByIndividual[i], individuals[i])
    end

    for i = 1:runS.numberOfIterations
        individuals = advanceIteration.(individuals)

        # Creating p_c% new individuals with the crossover
        # operator, choosing parents based on fitness.
        newIndividuals = [
            randomCrossover(individuals, (gaS.populationSize + (i-1)*(numberOfNewIndividualsPerCrossover) + j), i, runCrossover) for
            j = 1:numberOfNewIndividualsPerCrossover
        ]
        newIndividuals = [calcFitnessIndividual(c, calcFitness) for c in newIndividuals]

        # Add them to the chromosome pool
        append!(individuals, newIndividuals)


        # Mutating individuals
        individuals = collect(map(x -> runMutationIndividual(x, runMutation), individuals))

        individuals = [calcFitnessIndividual(c, calcFitness) for c in individuals]

        for ind in individuals
            push!(historyByIndividual[ind.id], ind)
            for node in ind.chromosome
                stats[node, i] += 1
                avgFit[node, i] += ind.fitness
            end
        end

        # Sorting fitness scores
        individuals = sort(individuals, by=x -> x.fitness, rev=true)

        fitnessMax = deepcopy(individuals[1])

        # Choosing the elit
        elitNumber = Int(ceil(gaS.populationSize * gaS.elitRate))
        elitIndividuals = deepcopy(individuals[1:elitNumber])



        restNumber = gaS.populationSize - elitNumber

        # Choosing the rest randomly from the others
        # restIds = [rand((elitNumber+1):length(individuals)) for _ = 1:restNumber]
        restIds = shuffle(collect((elitNumber+1):length(individuals)))[1:restNumber]
        restIndividuals = map(x -> deepcopy(individuals[x]), restIds)

        #= Choosing the rest with diversity in mind 
        avgDifferentNodes = [
            mean(
                [length(i.chromosome) - count(i.chromosome .∈ j.chromosome) for j in elitIndividuals]
            )
            for i in individuals[(elitNumber+1):end]
        ]
        sortedAvgDiff = sortperm(avgDifferentNodes, rev=true)
        restIndividuals = map(x -> copy(individuals[elitNumber .+ sortedAvgDiff]), sortedAvgDiff[1:restNumber])
=#

        individuals = vcat(elitIndividuals, restIndividuals)



        if fitnessMax.fitness > maxVal
            maxVec = deepcopy(fitnessMax.chromosome)
            maxVal = deepcopy(fitnessMax.fitness)
        end


        push!(historyByIterations,
            Iteration(
                deepcopy(individuals),
                individuals[1].id,
                maxVal,
                maxVec,
                stats[:, i],
                avgFit[:, i] ./ [max(x, 1) for x in stats[:, i]]
            ))
    end

    open("individual_history.json", "w") do io
        println(io, JSON.json(historyByIndividual))
    end
    open("iteration_history.json", "w") do io
        println(io, JSON.json(historyByIterations))
    end

    maxVec, maxVal, logs
end