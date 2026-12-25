package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Musky octopus, Moschuskrake, élédone musquée. A small spotted octopus of the sand, with one row of suckers. */
public class MuskyOctopus extends WildFish
{
    public MuskyOctopus(EntityType<? extends MuskyOctopus> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MUSKY_OCTOPUS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.musky_octopus.";
    }
}
