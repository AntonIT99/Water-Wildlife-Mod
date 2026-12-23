package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.platform.WildlifeConfig;

import net.minecraft.resources.ResourceLocation;
import net.minecraft.world.level.Level;

import java.util.List;

/**
 * Where this mod's animals live by themselves. Real animals fit the Overworld; whether they fit another mod's
 * dimension is for the player to say. What someone puts there by bucket or spawn egg lives anywhere.
 */
public final class Dimensions
{
    private Dimensions()
    {}

    public static boolean haveAnimals(Level level)
    {
        return level.dimension() == Level.OVERWORLD || isListed(level.dimension().location(), WildlifeConfig.additionalDimensions());
    }

    static boolean isListed(ResourceLocation dimension, List<? extends String> listed)
    {
        // Compared as names, so that one without a namespace means vanilla's, as everywhere in the game.
        return listed.stream().anyMatch(name -> dimension.equals(ResourceLocation.tryParse(name)));
    }
}
