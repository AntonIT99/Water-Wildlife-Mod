package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Great red hermit crab, Großer Roter Einsiedlerkrebs, grand pagure rouge. Plants sea anemones on the shell it lives in. */
public class GreatRedHermitCrab extends WildWalker
{
    public GreatRedHermitCrab(EntityType<? extends GreatRedHermitCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREAT_RED_HERMIT_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.great_red_hermit_crab.";
    }
}
