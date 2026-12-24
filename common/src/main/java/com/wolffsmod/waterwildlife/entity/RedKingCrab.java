package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red king crab, Königskrabbe, crabe royal du Kamtchatka. A relative of the hermit crabs. */
public class RedKingCrab extends WildWalker
{
    public RedKingCrab(EntityType<? extends RedKingCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_KING_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_king_crab.";
    }
}
