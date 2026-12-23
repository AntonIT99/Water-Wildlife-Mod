package com.wolffsmod.waterwildlife.dev;

import net.minecraft.gametest.framework.GameTest;

import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.function.Consumer;
import java.util.stream.Collectors;

/**
 * Which game tests a run registers, chosen with {@code -PgameTests=}: groups or single tests, separated by commas.
 * A new species cannot change how a barracuda hunts, so it need not wait for that test.
 */
public final class GameTestSelection
{
    private static final String PROPERTY = "waterwildlife.gameTests";
    private static final String ALL = "all";
    private static final String SPECIES = "species";
    private static final String BEHAVIOUR = "behaviour";
    private static final String COST = "cost";
    /** What the facts of a species can break: items, saving, buckets, the guide and its place in a community. tools/check.py reads these names too. */
    private static final Set<String> OF_SPECIES = Set.of("aKilledFishIsAsLongAsItWas", "aFishCanBeCutIntoFillets", "anOctopusIsCutIntoItsArms", "aFishIsTheSameAfterLoading",
        "aFishIsTheSameAfterABucket", "aRareColourHasItsOwnEggAndStays", "aLongFishDoesNotFitIntoABucket", "theGuideCanBeCompleted", "revealingTheGuideCanBeUndone", "theGuideInHandTellsTheRegion",
        "aLakeFillsWithWhatLivesInIt", "aCaveFillsWithFishOfCaves", "anOverfishedLakeRecovers");
    /** Takes as long as all others together, and only changed code can change its result. */
    private static final Set<String> OF_COST = Set.of("aFullServerStaysWithinItsBudget");

    private GameTestSelection()
    {}

    public static void register(Consumer<Method> registrar)
    {
        List<String> wanted = List.of(System.getProperty(PROPERTY, ALL).split(","));
        List<Method> tests = Arrays.stream(WildlifeGameTests.class.getDeclaredMethods()).filter(method -> method.isAnnotationPresent(GameTest.class)).toList();
        Set<String> names = tests.stream().map(Method::getName).collect(Collectors.toSet());
        // A name that nothing matches would otherwise pass as a run without failures.
        List<String> unknown = new ArrayList<>(wanted);
        unknown.addAll(OF_SPECIES);
        unknown.addAll(OF_COST);
        unknown.removeAll(names);
        unknown.removeAll(List.of(ALL, SPECIES, BEHAVIOUR, COST));
        // The log of the game tests writes names in lower case.
        unknown.removeIf(name -> names.stream().anyMatch(name::equalsIgnoreCase));
        if (!unknown.isEmpty())
            throw new IllegalArgumentException("There are no game tests " + unknown);
        tests.stream().filter(test -> wanted.stream().anyMatch(choice -> matches(choice, test.getName()))).forEach(registrar);
    }

    private static boolean matches(String choice, String name)
    {
        return choice.equals(ALL) || choice.equals(groupOf(name)) || choice.equalsIgnoreCase(name);
    }

    private static String groupOf(String name)
    {
        return OF_SPECIES.contains(name) ? SPECIES : OF_COST.contains(name) ? COST : BEHAVIOUR;
    }
}
