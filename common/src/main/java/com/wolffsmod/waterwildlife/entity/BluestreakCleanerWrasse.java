package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bluestreak cleaner wrasse, Gewöhnlicher Putzerfisch, labre nettoyeur. Slim and blue with a black stripe. */
public class BluestreakCleanerWrasse extends WildFish
{
    public BluestreakCleanerWrasse(EntityType<? extends BluestreakCleanerWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUESTREAK_CLEANER_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bluestreak_cleaner_wrasse.";
    }
}
