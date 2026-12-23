package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** California sheephead, Kalifornischer Schafkopf, labre californien. The large ones are males in black and red. */
public class CaliforniaSheephead extends WildFish
{
    public CaliforniaSheephead(EntityType<? extends CaliforniaSheephead> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CALIFORNIA_SHEEPHEAD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.california_sheephead.";
    }
}
