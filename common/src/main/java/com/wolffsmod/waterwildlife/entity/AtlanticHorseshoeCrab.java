package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic horseshoe crab, Atlantischer Pfeilschwanzkrebs, limule. Closer to spiders than to crabs. */
public class AtlanticHorseshoeCrab extends WildWalker
{
    public AtlanticHorseshoeCrab(EntityType<? extends AtlanticHorseshoeCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_HORSESHOE_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_horseshoe_crab.";
    }
}
