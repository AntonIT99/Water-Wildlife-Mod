package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Dumbo octopus, Dumbo-Oktopus, pieuvre dumbo. Rows over the deepest ground with fins like ears. */
public class DumboOctopus extends WildFish
{
    public DumboOctopus(EntityType<? extends DumboOctopus> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.DUMBO_OCTOPUS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.dumbo_octopus.";
    }
}
