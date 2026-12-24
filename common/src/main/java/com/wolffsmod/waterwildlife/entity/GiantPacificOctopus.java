package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant Pacific octopus, Pazifischer Riesenkrake, pieuvre géante du Pacifique. The largest octopus, creeps over the bottom at night. */
public class GiantPacificOctopus extends WildFish
{
    public GiantPacificOctopus(EntityType<? extends GiantPacificOctopus> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_PACIFIC_OCTOPUS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_pacific_octopus.";
    }
}
