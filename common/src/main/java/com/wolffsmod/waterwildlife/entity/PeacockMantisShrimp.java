package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Peacock mantis shrimp, Bunter Fangschreckenkrebs, squille multicolore. Smashes shells with its clubs. */
public class PeacockMantisShrimp extends WildFish
{
    public PeacockMantisShrimp(EntityType<? extends PeacockMantisShrimp> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PEACOCK_MANTIS_SHRIMP;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.peacock_mantis_shrimp.";
    }
}
