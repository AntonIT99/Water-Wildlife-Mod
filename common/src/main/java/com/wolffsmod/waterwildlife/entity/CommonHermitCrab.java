package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common hermit crab, Gemeiner Einsiedlerkrebs, bernard-l'ermite commun. Lives in the shell of a whelk. */
public class CommonHermitCrab extends WildWalker
{
    public CommonHermitCrab(EntityType<? extends CommonHermitCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_HERMIT_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_hermit_crab.";
    }
}
