package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Greater blue-ringed octopus, Großer Blaugeringelter Krake, poulpe à anneaux bleus. Tiny and deadly. */
public class GreaterBlueRingedOctopus extends WildFish
{
    public GreaterBlueRingedOctopus(EntityType<? extends GreaterBlueRingedOctopus> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREATER_BLUE_RINGED_OCTOPUS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.greater_blue_ringed_octopus.";
    }
}
