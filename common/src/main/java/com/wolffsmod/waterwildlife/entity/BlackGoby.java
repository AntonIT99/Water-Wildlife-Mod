package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Black goby, Schwarzgrundel, gobie noir. A goby of sand and mud with long threads on its first dorsal fin. */
public class BlackGoby extends WildFish
{
    public BlackGoby(EntityType<? extends BlackGoby> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACK_GOBY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.black_goby.";
    }
}
