package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Rohu, Rohu, rohu. The great carp of the rivers of India. */
public class Rohu extends WildFish
{
    public Rohu(EntityType<? extends Rohu> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ROHU;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.rohu.";
    }
}
