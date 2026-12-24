package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Brown meagre, Meerrabe, corb. Hovers at its rocks on black fins with white edges. */
public class BrownMeagre extends WildFish
{
    public BrownMeagre(EntityType<? extends BrownMeagre> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BROWN_MEAGRE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.brown_meagre.";
    }
}
