package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Senator wrasse, Senator-Lippfisch, labre sénateur. All begin as females; males wear the purple stripe of a senator. */
public class SenatorWrasse extends WildFish
{
    public SenatorWrasse(EntityType<? extends SenatorWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SENATOR_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.senator_wrasse.";
    }
}
