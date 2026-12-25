package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Freshwater blenny, Süßwasser-Schleimfisch, blennie fluviatile. One of the few blennies that left the sea. */
public class FreshwaterBlenny extends WildFish
{
    public FreshwaterBlenny(EntityType<? extends FreshwaterBlenny> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FRESHWATER_BLENNY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.freshwater_blenny.";
    }
}
