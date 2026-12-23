package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Trahira or wolf fish, Trahira, traíra. A toothy hunter that waits among water plants. */
public class Trahira extends WildFish
{
    public Trahira(EntityType<? extends Trahira> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TRAHIRA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.trahira.";
    }
}
