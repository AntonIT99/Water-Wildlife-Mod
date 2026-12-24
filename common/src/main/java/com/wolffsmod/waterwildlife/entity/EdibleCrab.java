package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Edible crab, Taschenkrebs, tourteau. Broad brown shell with a pie-crust edge and black claw tips. */
public class EdibleCrab extends WildWalker
{
    public EdibleCrab(EntityType<? extends EdibleCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EDIBLE_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.edible_crab.";
    }
}
