package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Skipjack tuna, Echter Bonito, bonite à ventre rayé. The tuna of most tins. */
public class SkipjackTuna extends WildFish
{
    public SkipjackTuna(EntityType<? extends SkipjackTuna> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SKIPJACK_TUNA;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.skipjack_tuna.";
    }
}
