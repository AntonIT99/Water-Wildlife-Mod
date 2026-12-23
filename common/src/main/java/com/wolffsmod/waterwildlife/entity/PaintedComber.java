package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Painted comber, Schriftbarsch, serran écriture. */
public class PaintedComber extends WildFish
{
    public PaintedComber(EntityType<? extends PaintedComber> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PAINTED_COMBER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.painted_comber.";
    }
}
