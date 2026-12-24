package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Comber, Sägebarsch, serran chevrette. The slender relative of the painted comber, with bars cut by a pale stripe. */
public class Comber extends WildFish
{
    public Comber(EntityType<? extends Comber> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMBER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.comber.";
    }
}
