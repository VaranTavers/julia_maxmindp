# Algorithm that perturbs the weights every 50 turns

#= OLD
function perturb(mat)
    maxMat = maximum(mat)

    value = rand(1:20) / 100

    rands = rand(Float64, size(mat))

    newVals = (rands .< value) .* maxMat

    #@show newVals
    #@show mat

    @show count(newVals .> 0)

    mat + newVals
end

function perturb(mat)
    maxMat = maximum(mat)

    rands = rand(Float64, size(mat))

    ot = 100 + maxMat .- mat
    #print(mat)
    #newVals =  ot
    newVals = rands .* ot
    #@show newVals
    #@show mat

    #    @show count(newVals .> 0)

    newVals
end

=#

function perturb(mat)
    maxMat = maximum(mat)
    avgMat = mean(mat)


    rands = rand(Float64, size(mat))

    newVals = (rands .< (avgMat / 2)) .* maxMat

    #@show newVals
    #@show mat

    #@show count(newVals .> 0)

    mat + newVals
end

function maxmindp_genetic_perturbations(
    runS::RunSettings,
    gaS::GeneticSettings;
    fitF=DispersionProblems.calculateMinSumdp,
    partFitF=DispersionProblems.calculateSumdp,
    turnLength=50
)
    # Initializing values and functions for later use
    n, _ = size(runS.minDists)
    stats = zeros((n, runS.numberOfIterations))
    avgFit = zeros((n, runS.numberOfIterations))
    numberOfPoints, _ = size(runS.minDists)

    chromosomes = gaS.initAlg(gaS.populationSize, runS.k, runS.minDists)

    actualMinDists = runS.minDists

    # Initializing global maximum as one of the given chromosome
    maxVal = maximum(fitF(chromosomes[1], actualMinDists))
    maxVec = copy(chromosomes[1])

    # Initializing logging
    logs = []

    fitness = collect(map(x -> maximum(fitF(x, actualMinDists)), chromosomes))
    isPerturbed = true
    for i = 1:runS.numberOfIterations
        if i % turnLength == 1
            isPerturbed = true
            actualMinDists = perturb(runS.minDists)
        end
        if i % turnLength == 11
            isPerturbed = false
            actualMinDists = copy(runS.minDists)
        end
        # Creating p_c% new individuals with the crossover
        # operator, choosing parents based on fitness.
        newChromosomes = [
            gaS.crossoverSelAlg(chromosomes, fitness, (left, right) -> gaS.crossoverAlg(left, right, actualMinDists, partFitF)) for
            _ = 1:Int(ceil(gaS.populationSize*gaS.crossoverRate))
        ]
        newFitness = collect(map(x -> maximum(fitF(x, actualMinDists)), newChromosomes)) #TODO: FIX this and test!!!!

        # Add them to the chromosome pool
        append!(chromosomes, newChromosomes)
        append!(fitness, newFitness)

        # Mutating individuals
        chromosomes = collect(map(x -> rand() < gaS.mutationRate ? gaS.mutationAlg(numberOfPoints, x, actualMinDists, partFitF) : x, chromosomes))

        # Recalculating fitness for new individuals
        fitness = collect(map(x -> maximum(fitF(x, actualMinDists)), chromosomes))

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


        if !isPerturbed && fitnessMaxVal > maxVal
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
