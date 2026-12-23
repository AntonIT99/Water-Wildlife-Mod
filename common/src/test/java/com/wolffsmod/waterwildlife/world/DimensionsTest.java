package com.wolffsmod.waterwildlife.world;

import org.junit.jupiter.api.Test;

import net.minecraft.resources.ResourceLocation;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DimensionsTest
{
    private static final ResourceLocation TWILIGHT = ResourceLocation.tryParse("twilightforest:twilight_forest");

    @Test
    void onlyListedDimensionsCount()
    {
        assertFalse(Dimensions.isListed(TWILIGHT, List.of()));
        assertFalse(Dimensions.isListed(TWILIGHT, List.of("aether:the_aether", "twilight_forest")));
        assertTrue(Dimensions.isListed(TWILIGHT, List.of("aether:the_aether", "twilightforest:twilight_forest")));
        assertTrue(Dimensions.isListed(ResourceLocation.tryParse("minecraft:the_end"), List.of("the_end")));
    }

    @Test
    void aMistypedNameDoesNoHarm()
    {
        assertTrue(Dimensions.isListed(TWILIGHT, List.of("Not a name!", "", "twilightforest:twilight_forest")));
    }
}
