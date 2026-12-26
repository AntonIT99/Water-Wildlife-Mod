package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Southern King Crab, Südliche Königskrabbe, Crabe royal de Patagonie. */
public class SouthernKingCrab extends WildWalker
{
    public SouthernKingCrab(EntityType<? extends SouthernKingCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SOUTHERN_KING_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.southern_king_crab.";
    }
}
