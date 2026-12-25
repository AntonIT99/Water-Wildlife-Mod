package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Brown comber, Brauner Sägebarsch, serran hépate. A small comber with dark bars and black pelvic fins. */
public class BrownComber extends WildFish
{
    public BrownComber(EntityType<? extends BrownComber> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BROWN_COMBER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.brown_comber.";
    }
}
