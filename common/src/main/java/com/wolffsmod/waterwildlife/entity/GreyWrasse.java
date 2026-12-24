package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Grey wrasse, Grauer Lippfisch, crénilabre cendré. A plain wrasse of seagrass and lagoons with a black spot low on the tail root. */
public class GreyWrasse extends WildFish
{
    public GreyWrasse(EntityType<? extends GreyWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREY_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.grey_wrasse.";
    }
}
