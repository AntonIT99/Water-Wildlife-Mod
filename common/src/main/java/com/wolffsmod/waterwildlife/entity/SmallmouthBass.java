package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Smallmouth bass, Schwarzbarsch, achigan à petite bouche. The bass of clear, stony rivers. */
public class SmallmouthBass extends WildFish
{
    public SmallmouthBass(EntityType<? extends SmallmouthBass> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SMALLMOUTH_BASS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.smallmouth_bass.";
    }
}
