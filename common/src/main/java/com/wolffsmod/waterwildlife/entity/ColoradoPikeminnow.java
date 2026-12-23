package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Colorado pikeminnow, Colorado-Hechtkärpfling, sauvagesse du Colorado. The largest minnow of North America. */
public class ColoradoPikeminnow extends WildFish
{
    public ColoradoPikeminnow(EntityType<? extends ColoradoPikeminnow> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COLORADO_PIKEMINNOW;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.colorado_pikeminnow.";
    }
}
