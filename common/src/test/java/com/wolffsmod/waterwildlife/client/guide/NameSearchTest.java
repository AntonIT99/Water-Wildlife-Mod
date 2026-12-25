package com.wolffsmod.waterwildlife.client.guide;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.function.Function;

import static org.junit.jupiter.api.Assertions.assertEquals;

class NameSearchTest
{
    private static final List<String> NAMES = List.of("Grayling Thymallus thymallus", "Undulate ray Raja undulata", "Rhône-Ströber Zingel asper", "Weißer Hai Carcharodon carcharias");

    private static List<String> find(String query)
    {
        return NameSearch.find(NAMES, query, Function.identity()).stream().map(name -> name.split(" ")[0]).toList();
    }

    @Test
    void accentsCapitalsAndHyphensDoNotMatter()
    {
        assertEquals(List.of("Rhône-Ströber"), find("STROBER"));
        assertEquals(List.of("Rhône-Ströber"), find("rhone strö"));
        assertEquals(List.of("Rhône-Ströber"), find("rhône-"));
        assertEquals(List.of("Weißer"), find("weisser"));
    }

    @Test
    void theLatinNameAndWordsInAnyOrderAreFound()
    {
        assertEquals(List.of("Weißer"), find("carcharias"));
        assertEquals(List.of("Undulate"), find("ray undulate"));
        assertEquals(List.of(), find("ray shark"));
    }

    @Test
    void beginningsOfWordsComeFirst()
    {
        assertEquals(List.of("Undulate", "Grayling"), find("ray"));
    }

    @Test
    void nothingTypedFindsNothing()
    {
        assertEquals(List.of(), find("  "));
        assertEquals(List.of(), find("-"));
    }
}
