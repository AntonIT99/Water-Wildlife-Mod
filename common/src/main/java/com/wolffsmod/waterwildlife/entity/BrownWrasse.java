package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Brown wrasse, Brauner Lippfisch, merle. A heavy dark wrasse whose fins are edged with blue. */
public class BrownWrasse extends WildFish
{
    public BrownWrasse(EntityType<? extends BrownWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BROWN_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.brown_wrasse.";
    }
}
