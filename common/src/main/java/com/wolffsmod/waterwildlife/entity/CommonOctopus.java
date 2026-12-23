package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common octopus, Gewöhnlicher Krake, poulpe commun. Creeps over the bottom at night. */
public class CommonOctopus extends WildFish
{
    public CommonOctopus(EntityType<? extends CommonOctopus> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_OCTOPUS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_octopus.";
    }
}
