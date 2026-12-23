package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mexican hogfish, Mexikanischer Schweinslippfisch, pourceau mexicain. Large males grow a hump and streamers. */
public class MexicanHogfish extends WildFish
{
    public MexicanHogfish(EntityType<? extends MexicanHogfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MEXICAN_HOGFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mexican_hogfish.";
    }
}
